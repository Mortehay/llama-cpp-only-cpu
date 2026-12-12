#!/usr/bin/env bash
# LAN reachability on a NATIVE Linux host - the counterpart of the WSL
# portproxy pair (lan-check reads netsh, lan-expose runs lan-expose.ps1).
#
#   scripts/lan-native.sh check  [ports...]   read-only, no sudo
#   scripts/lan-native.sh expose [ports...]   ufw allow from the LAN subnet (sudo), then check
#
# There is no portproxy on a native host: a port compose publishes on 0.0.0.0
# is on the LAN as soon as the container starts. So `check` asks the questions
# that still matter here:
#   - is something listening on the port, on all interfaces (not just 127.0.0.1)?
#   - does it answer HTTP at the host's LAN address?
#   - is anything published to the LAN that should NOT be (Postgres, Redis)?
#
# Docker-published ports normally BYPASS ufw (dockerd's iptables rules run
# before ufw's), so an active ufw usually does not block them. `expose` adds
# subnet-scoped ufw rules anyway - for ports served outside Docker, and for
# hosts where the firewall does filter forwarded traffic. Probing our own LAN
# address from this host cannot prove another machine gets through; test from
# a second machine with `curl http://<lan-ip>:8001/docs` when in doubt.
set -uo pipefail

mode="${1:-check}"; shift || true
ports=("$@")
[ ${#ports[@]} -gt 0 ] || ports=(8001 7860 8002 3000 3001)
REQUIRED=8001          # the sprite API; the others are optional services
NEVER_LAN=(5432 6379)  # Postgres (default password) and Redis (no auth)

# LAN address = the source address of the default route. NOT `hostname -I | first`,
# which on a Docker host is usually a bridge (172.17.0.1).
lan_ip=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<NF;i++) if($i=="src"){print $(i+1); exit}}')
lan_dev=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<NF;i++) if($i=="dev"){print $(i+1); exit}}')
lan_net=$(ip -4 route show dev "$lan_dev" scope link 2>/dev/null | awk '$1 ~ /\// {print $1; exit}')
if [ -z "$lan_ip" ]; then
  echo "No default route - this host is not on a network." >&2
  exit 1
fi

listen_scope() {  # all | local | none
  local p=$1 addrs
  addrs=$(ss -ltnH "( sport = :$p )" 2>/dev/null | awk '{print $4}')
  [ -z "$addrs" ] && { echo none; return; }
  if echo "$addrs" | grep -qE '^(0\.0\.0\.0|\*|\[::\]):'; then echo all; else echo local; fi
}

check() {
  echo "LAN address: $lan_ip on $lan_dev (${lan_net:-subnet unknown})"
  local bad=0 p scope code
  for p in "${ports[@]}"; do
    scope=$(listen_scope "$p")
    case $scope in
      none)
        if [ "$p" = "$REQUIRED" ]; then
          echo "DOWN   :$p  nothing listening - is the stack up? (make up)"; bad=1
        else
          echo "-      :$p  nothing listening (optional service not running)"
        fi ;;
      local)
        echo "LOCAL  :$p  listens on 127.0.0.1 only - LAN clients cannot reach it"
        [ "$p" = "$REQUIRED" ] && bad=1 ;;
      all)
        code=$(curl -s -o /dev/null -m 4 -w '%{http_code}' "http://$lan_ip:$p/" || true)
        if [ -n "$code" ] && [ "$code" != "000" ]; then
          echo "ok     http://$lan_ip:$p/  (HTTP $code)"
        else
          echo "NOANS  :$p  listening on all interfaces but no HTTP answer at $lan_ip"
          [ "$p" = "$REQUIRED" ] && bad=1
        fi ;;
    esac
  done
  for p in "${NEVER_LAN[@]}"; do
    if [ "$(listen_scope "$p")" = all ]; then
      echo "WARN   :$p  published to the LAN. Compose binds it to 127.0.0.1 by default"
      echo "            (DB_PUBLISH_HOST / REDIS_PUBLISH_HOST); recreate it to apply:"
      echo "            docker compose ... up -d --force-recreate db redis"
    fi
  done
  if [ $bad -ne 0 ]; then
    echo "LAN clients cannot reach the sprite API."
    return 1
  fi
}

expose() {
  if ! command -v ufw >/dev/null 2>&1; then
    echo "ufw not installed - nothing to open; published ports are already on the LAN."
  elif [ -z "$lan_net" ]; then
    echo "Could not work out the LAN subnet for $lan_dev; not adding firewall rules." >&2
    return 1
  else
    echo "Allowing ${ports[*]} from $lan_net in ufw (sudo)..."
    local p
    for p in "${ports[@]}"; do
      sudo ufw allow from "$lan_net" to any port "$p" proto tcp comment "sprite-generator LAN" \
        || { echo "ufw failed for :$p" >&2; return 1; }
    done
  fi
  echo
  check
}

case "$mode" in
  check)  check ;;
  expose) expose ;;
  *) echo "usage: $0 check|expose [ports...]" >&2; exit 2 ;;
esac
