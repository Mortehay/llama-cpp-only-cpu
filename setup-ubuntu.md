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
never downloads them. Then open http://localhost:8001.

## 6. What does not apply on native Ubuntu

These targets and steps exist only for WSL2 on Windows. They call
`powershell.exe` or `wsl.exe`, so skip them here:

| WSL step | On native Ubuntu |
|---|---|
| `scripts/wsl-keepalive.ps1` after every reboot | not needed; nothing sweeps the host |
| `make lan-expose` / `make lan-check` (Windows portproxy) | not needed; ports bind on the host directly |
| `make compact-wsl` (VHDX compaction) | not needed; check disk with plain `df` |
| "`df` lies, check `Get-PSDrive C`" | `df` is accurate here |
| "use `wsl -d Ubuntu -u root`, not `sudo`" | use `sudo` normally |
| `nvidia-smi` cannot see host VRAM | it can; guest and host are the same |

To reach the stack from other machines on the LAN, open the ports
(`8001`, `7860`, `8002`, plus `3000`/`3001` for the dashboards) in the host
firewall if one is on, e.g. `sudo ufw allow 8001/tcp`. This firewall step has
not been verified on a native host.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `could not select device driver "nvidia"` | no container toolkit | `make setup-gpu` |
| `make up`: "Docker has no 'nvidia' runtime" | same, caught early | `make setup-gpu` |
| `read-only file system` at `/models-hq/unet/gguf` | `COMFY_MODELS_DIR` unset or missing `unet/gguf` | set it in `.env`, re-run `make up` |
| `host-dirs`: "Not writable by ..." | dockerd created the dir as root | `sudo chown -R "$USER": <dir>` |
| `permission denied` on `/var/run/docker.sock` | user not in the `docker` group | `usermod -aG docker`, then re-login |
| stack up, generation does nothing | `models/` empty | `make provision` |
