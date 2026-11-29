#!/usr/bin/env bash
# Give Docker access to the NVIDIA card on a native Ubuntu host.
#
# The driver alone is not enough. `nvidia-smi` on the host passing proves the
# kernel module works; containers additionally need the NVIDIA Container
# Toolkit and an `nvidia` runtime registered with dockerd. Without it every
# GPU service fails at create time with:
#   could not select device driver "nvidia" with capabilities: [[gpu]]
#
# Under WSL2 this was installed inside the distro by hand and never recorded,
# which is why moving to bare-metal Ubuntu surfaced it.
#
# Idempotent: re-running only re-applies the config and restarts dockerd.
# Restarting dockerd stops EVERY container on this host, including other
# projects' - run it between builds.
#
# Usage:  sudo scripts/setup-nvidia-docker.sh     (or: make setup-gpu)
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Run as root: sudo $0" >&2
  exit 1
fi

if grep -qi microsoft /proc/version 2>/dev/null; then
  echo "This is WSL. The toolkit install is the same, but the driver comes from"
  echo "Windows - do NOT install an nvidia-driver package inside the distro."
fi

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi fails on the host. Install the driver first, e.g.:" >&2
  echo "  sudo ubuntu-drivers install && sudo reboot" >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is not installed." >&2
  exit 1
fi

keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
list=/etc/apt/sources.list.d/nvidia-container-toolkit.list

if ! dpkg -s nvidia-container-toolkit >/dev/null 2>&1; then
  echo "--- Adding NVIDIA container toolkit apt repo"
  apt-get update -qq
  apt-get install -y -qq curl gpg ca-certificates
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --batch --yes --dearmor -o "$keyring"
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed "s#deb https://#deb [signed-by=$keyring] https://#g" > "$list"
  echo "--- Installing nvidia-container-toolkit"
  apt-get update -qq
  apt-get install -y nvidia-container-toolkit
else
  echo "--- nvidia-container-toolkit already installed: $(dpkg-query -W -f='${Version}' nvidia-container-toolkit)"
fi

echo "--- Registering the nvidia runtime with dockerd (/etc/docker/daemon.json)"
nvidia-ctk runtime configure --runtime=docker

echo "--- Restarting dockerd"
systemctl restart docker

echo "--- Verifying from inside a container"
if docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L; then
  echo "OK: containers can see the GPU. Now: make up"
else
  echo "Container still cannot see the GPU. Check: docker info | grep -i runtimes" >&2
  exit 1
fi
