#!/usr/bin/env bash
# Create the compose bind-mount sources as the invoking user BEFORE compose runs.
#
# A missing bind source is created by dockerd as root. On a fresh native
# Ubuntu host (2026-11-30) that left models/, images/ and audio/ root-owned,
# so `make provision` could not write weights into them.
#
# Worse, /models-hq is mounted :ro and image-gguf/transformers is nested at
# /models-hq/unet/gguf. runc must mkdir that mountpoint inside the read-only
# parent, and fails at container create with
#   make mountpoint "/models-hq/unet/gguf": ... read-only file system
# unless unet/gguf already exists in COMFY_MODELS_DIR on the host.
#
# Relative paths in .env resolve against compose/develop, as compose does.
set -euo pipefail

cd "$(dirname "$0")/../compose/develop"

val() { grep -E "^$1=" .env 2>/dev/null | tail -1 | cut -d= -f2- || true; }

models=$(val MODELS_DIR);        models=${models:-../../models}
comfy=$(val COMFY_MODELS_DIR);   comfy=${comfy:-/mnt/d/comfy-hq/models}
images=$(val IMAGES_DIR);        images=${images:-../../images}
audio=$(val AUDIO_DIR);          audio=${audio:-../../audio}

me=$(id -un)
rc=0
for d in "$models/image-gguf/transformers" "$comfy/unet/gguf" "$images" "$audio"; do
  mkdir -p "$d" 2>/dev/null || true
  if [ ! -d "$d" ] || [ ! -w "$d" ]; then
    owner=$(stat -c %U "$d" 2>/dev/null || stat -c %U "$(dirname "$d")" 2>/dev/null || echo '?')
    echo "Not writable by $me: $d (owner: $owner)"
    rc=1
  fi
done

if [ "$rc" -ne 0 ]; then
  echo ""
  echo "dockerd probably created these as root on an earlier 'up'. Fix once with:"
  echo "  sudo chown -R $me: <each top-level dir above>"
fi
exit "$rc"
