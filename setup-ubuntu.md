# Setting up on native Ubuntu

The stack was built on WSL2 Ubuntu and still runs there. This page covers a
**bare-metal Ubuntu host** with an NVIDIA card. First done on 2026-11-30
(Ubuntu 26.04, RTX 3060 12 GB, driver 595.99). The compose files are the same
on both hosts. What differs is host setup and a few WSL-only targets.

For everything after the stack is up (tiers, storage, API), see
[README.md](README.md) "First run". This page covers what native Ubuntu needs
before and around those steps.

## 1. Prerequisites

```bash
# NVIDIA driver. Reboot after installing it.
sudo ubuntu-drivers install && sudo reboot
nvidia-smi                      # must list the card

# Docker Engine (docker-ce from Docker's apt repo, not Docker Desktop or the
# snap), plus the compose plugin. Let your user run docker without sudo:
sudo usermod -aG docker "$USER"  # then log out and back in
```

## 2. Give Docker the GPU: `make setup-gpu`

**A working `nvidia-smi` on the host is not enough.** Without the NVIDIA
Container Toolkit, every GPU service fails at `make up` with:

```
could not select device driver "nvidia" with capabilities: [[gpu]]
```

Check: `docker info | grep -i runtimes` lists only `runc`.

Fix it once per host:

```bash
make setup-gpu       # = sudo scripts/setup-nvidia-docker.sh
```

The script:

1. adds NVIDIA's apt repo;
2. installs `nvidia-container-toolkit`;
3. runs `nvidia-ctk runtime configure --runtime=docker`;
4. restarts dockerd;
5. runs `nvidia-smi` inside a CUDA container to check that it worked.

It is safe to re-run. **Restarting dockerd stops every container on the
host**, so run it between builds.

`make up` and `make build` now refuse early (`require-gpu`) when Docker has no
`nvidia` runtime or CDI spec. They point you to `make setup-gpu`.

`make gpu-check` confirms access from inside a container at any time.

### Keep unattended-upgrades away from the driver

Ubuntu's unattended-upgrades will update the NVIDIA driver while the machine
is running. That breaks the GPU until the next reboot. It happened on
2026-12-13: an upgrade at 13:25 replaced the 595.99.02 libraries with 595.112
while the 595.99.02 kernel module stayed loaded. Containers already running
kept working. The next `make up` failed with:

```
failed to fulfil mount request: open /run/nvidia-persistenced/socket: no such file or directory
```

The upgrade breaks three things at once:

- **The driver libraries no longer match the loaded kernel module.**
  `nvidia-smi` prints `Driver/library version mismatch`.
- **The persistence daemon is stopped.** The upgrade stops
  `nvidia-persistenced`, so its socket no longer exists.
- **Docker's GPU file list is out of date.** `/var/run/cdi/nvidia.yaml` still
  names that socket and the deleted 595.99.02 library paths.
  `nvidia-cdi-refresh` is supposed to rebuild the file, but it runs
  `nvidia-smi` first, and that fails on the mismatch.

**To recover, reboot, then run `make up`.** At boot the new kernel module
loads, the daemon starts, and `nvidia-cdi-refresh` rebuilds the spec before
dockerd starts. To check the rebuild worked:

```bash
nvidia-smi                                         # shows the new version
grep -c <new-version> /var/run/cdi/nvidia.yaml     # above 0
```

If the count is 0, rebuild the spec by hand:

```bash
sudo nvidia-ctk cdi generate --output=/var/run/cdi/nvidia.yaml
```

**To prevent it,** stop unattended-upgrades from touching the driver. Add
these lines inside the `Unattended-Upgrade::Package-Blacklist { ... };` block
of `/etc/apt/apt.conf.d/50unattended-upgrades`:

```
    "nvidia-";
    "libnvidia-";
```

Then upgrade the driver yourself with `sudo apt upgrade`, between builds, and
reboot straight after.

## 3. Configure `.env`

```bash
make env
$EDITOR compose/develop/.env
```

Set at least the following on Ubuntu:

| Variable | Value on native Ubuntu | Why |
|---|---|---|
| `HF_TOKEN` | your token | see README, one gated repo |
| `MODELS_DIR` | `../../models` (default) or a big local disk | weights, tens of GB |
| `COMFY_MODELS_DIR` | `../../models/comfy-hq` | **the default is the old WSL D: drive** |

Relative paths resolve against `compose/develop/`, the same way compose
resolves them.

### Putting weights on a second disk

The required tier is about 59 GB, and `tier=all` about 103 GB. If the system
disk is small, mount a data disk and point `MODELS_DIR` at it.

**Check that the disk is actually mounted first.** A folder named after a
disk is not the disk. `df -h <path>` shows which device a path really lives
on. If it shows `/`, downloads land on the system drive.

```bash
lsblk -f                                   # find the partition and its UUID
sudo mkdir -p /mnt/data
sudo mount /dev/sdX1 /mnt/data             # sdX1 = your partition from lsblk
ls /mnt/data                               # see what is already on it
sudo mkdir -p /mnt/data/models && sudo chown -R "$USER": /mnt/data/models

# Mount it on every boot. nofail keeps boot working if the disk is missing.
echo 'UUID=<uuid-from-lsblk> /mnt/data ext4 defaults,nofail 0 2' | sudo tee -a /etc/fstab
sudo mount -a && df -h /mnt/data           # check the fstab line before rebooting
```

Mounting does not erase anything. Do not format the partition until `ls`
shows nothing on it that you need. Do not mount over a directory that holds
files, such as the project checkout, because the mount hides them.

Then, in `compose/develop/.env`:

```
MODELS_DIR=/mnt/data/models
COMFY_MODELS_DIR=/mnt/data/models/comfy-hq
```

`make up` creates the subdirectories (`make host-dirs`), and `make provision`
downloads into them.

Docker's own data (images and build cache under `/var/lib/containerd`) stays
on the system disk. It grew to about 173 GB on the WSL box. If the system
disk is small, move it as well, via `data-root` in `/etc/docker/daemon.json`
and the containerd `root`. This is not covered here.

### Why `COMFY_MODELS_DIR` matters

The sprite services mount this tree read-only at `/models-hq`, with
`image-gguf/transformers` nested inside it at `/models-hq/unet/gguf`. When it
is unset, it falls back to `/mnt/d/comfy-hq/models`, a path that exists only
on the WSL box. On Ubuntu that path is missing, so:

1. dockerd creates an empty, root-owned `/mnt/d/comfy-hq/models`;
2. runc has to create the `unet/gguf` mount point inside a read-only mount;
3. `sprite_generator` fails to create:

```
error mounting ".../models/image-gguf/transformers" to rootfs at
"/models-hq/unet/gguf": ... mkdirat ...: read-only file system
```

Set `COMFY_MODELS_DIR` to a local path. `make up` creates `unet/gguf` there
for you (next section).

## 4. Directories: `make host-dirs`

If a bind-mount source does not exist, dockerd creates it **as root**. On a
fresh host, the first `make up` therefore leaves `models/`, `images/` and
`audio/` root-owned, and `make provision` cannot write weights into them.

`make up` and `make build` now run `make host-dirs` first. It creates these
directories as you:

- `$MODELS_DIR/image-gguf/transformers`
- `$COMFY_MODELS_DIR/unet/gguf`
- `$IMAGES_DIR`
- `$AUDIO_DIR`

It stops with a fix if any of them is not writable. If an earlier `up`
already created them as root, fix that once:

```bash
sudo chown -R "$USER": models images audio
```

That earlier run may also have left an empty `/mnt/d/comfy-hq/`. It is
harmless. Remove it with `sudo rm -r /mnt/d/comfy-hq` if you want.

## 5. Start, then fetch weights

```bash
make up                  # host-dirs -> require-gpu -> compose up -> migrations
make provision dry=1     # see sizes first, download nothing
make provision           # required tier; NOTHING else downloads weights
make api-key             # auth is enforced; every route is 401 until this runs
```

`make up` prints a warning listing any required weights that are missing. It
never downloads them.

`make provision` is safe to re-run, because finished models are skipped. On
an unstable link, run it in a loop so a dropped connection does not end the
run:

```bash
until make provision; do echo "retrying in 60s"; sleep 60; done
```

## 6. Build the UI and give it a key

**Build the React UI once per checkout.** It is a build artifact
(`src/sprite_generator/static/app/`, gitignored), so a fresh clone does not
have it. Without it, `/` falls back to the legacy page, which has no field
for a token. That page shows tabs named "Core Generator / Spritesheet
Generator / Settings & Diagnostics" and reads **"Worker unreachable - HTTP
401"**. The build runs in a `node:20-alpine` container, so the host needs no
Node:

```bash
bash scripts/build-frontend.sh
```

No restart is needed, because `/` checks for the build on every request.
Reload the page.

**Give the browser a key.** Auth is enforced. `make api-key` makes a key for
scripts, stored as `SPRITE_API_KEY` in `.env`, but the browser does not read
`.env`. Every route answers `Missing bearer token` until you paste a token
into the UI. Make a separate key for the browser, so either one can be
revoked without breaking the other:

```bash
docker exec sprite_generator python /app/scripts/mint-key.py \
    --name browser --scopes read,generate,admin
```

Copy the `sk_...` token. It is shown only once. Paste it into the
**Settings** tab of the React UI and save. The browser remembers it. The
`admin` scope lets that tab create and revoke keys later.

Then open http://localhost:8001.

## 7. What does not apply on native Ubuntu

These targets and steps exist only for WSL2 on Windows. They call
`powershell.exe` or `wsl.exe`, so skip them here:

| WSL step | On native Ubuntu |
|---|---|
| `scripts/wsl-keepalive.ps1` after every reboot | not needed; nothing sweeps the host |
| `make lan-expose` / `make lan-check` via the Windows portproxy | same targets, native script; see "LAN access" below |
| `make compact-wsl` (VHDX compaction) | not needed; check disk with plain `df` |
| "`df` lies, check `Get-PSDrive C`" | `df` is accurate here |
| "use `wsl -d Ubuntu -u root`, not `sudo`" | use `sudo` normally |
| `nvidia-smi` cannot see host VRAM | it can; guest and host are the same |

## 8. LAN access: `make lan-check`, `make lan-expose`

These are the same targets as on WSL. On a native host they run
`scripts/lan-native.sh` instead of the Windows portproxy scripts. There is no
portproxy here: a port that compose publishes on `0.0.0.0` is reachable on
the LAN as soon as its container starts, and stays reachable after a reboot.

```bash
make lan-check    # read-only, no sudo
make lan-expose   # adds ufw rules for the LAN subnet (sudo), then runs lan-check
```

`lan-check` reports on each port in `LAN_PORTS` (8001, 7860, 8002, 3000,
3001):

- `ok`: the port answers HTTP at the host's LAN address.
- `LOCAL`: it listens on 127.0.0.1 only.
- `-`: nothing is listening (an optional service that is not running).

The check fails only when the sprite API (8001) cannot be reached. It also
warns if Postgres (5432) or Redis (6379) are published to the LAN.

It works out the LAN address from the default route, not from `hostname -I`.
On a Docker host, `hostname -I` usually lists a bridge address such as
172.17.0.1 first.

**Docker-published ports normally bypass ufw**, because dockerd's iptables
rules run before ufw's. So an active ufw rarely blocks them, and a missing
`ufw allow` is rarely why something2 cannot connect. `lan-expose` adds
`ufw allow from <subnet>` rules anyway, for hosts where the firewall does
filter forwarded traffic. A check run from this host cannot prove that
another machine gets through. Confirm from a second machine with
`curl http://<lan-ip>:8001/docs`. Expect a 401 or a page; a timeout means
blocked.

**Postgres and Redis are bound to 127.0.0.1** (`DB_PUBLISH_HOST`,
`REDIS_PUBLISH_HOST`). On WSL only the forwarded ports reached the LAN. On a
native host every `0.0.0.0` publish does, which would put a database with
the default password and an unauthenticated Celery broker on the network.
Containers reach both over the compose network, so the binding changes
nothing for the stack. A stack started before this change still has them on
`0.0.0.0` until they are recreated:

```bash
docker compose -f compose/develop/docker-compose.yml -f compose/develop/docker-compose.cuda.yml \
  --env-file compose/develop/.env up -d --force-recreate db redis
```

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `could not select device driver "nvidia"` | no container toolkit | `make setup-gpu` |
| `make up`: "Docker has no 'nvidia' runtime" | same, caught early | `make setup-gpu` |
| `make up`: `open /run/nvidia-persistenced/socket: no such file or directory`; `nvidia-smi`: `Driver/library version mismatch` | unattended-upgrades updated the driver while the machine was running | reboot, then `make up`; to prevent it, see section 2 |
| `read-only file system` at `/models-hq/unet/gguf` | `COMFY_MODELS_DIR` unset or missing `unet/gguf` | set it in `.env`, re-run `make up` |
| `host-dirs`: "Not writable by ..." | dockerd created the dir as root | `sudo chown -R "$USER": <dir>` |
| `permission denied` on `/var/run/docker.sock` | user not in the `docker` group | `usermod -aG docker`, then re-login |
| stack up, generation does nothing | `models/` empty | `make provision` |
| UI shows "Worker unreachable - HTTP 401", with no field for a token | React UI not built, so `/` serves the legacy page | `bash scripts/build-frontend.sh`, then reload |
| `Missing bearer token. Send 'Authorization: Bearer <token>'` | browser has no key | mint a `browser` key and paste it into Settings (section 6) |
| `provision`: `[Errno -3] Try again`, or `CAS Client Error ... error sending request` | the network dropped mid-download; DNS fails first | check `journalctl -k \| grep wl`, then re-run (finished models are skipped) |
| Wi-Fi drops during long downloads (USB Realtek adapters especially) | Wi-Fi power saving | use Ethernet, or set `wifi.powersave = 2` in `/etc/NetworkManager/conf.d/` |
