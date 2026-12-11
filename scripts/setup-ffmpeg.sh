#!/usr/bin/env bash
# Install the exact ffmpeg autoclip is tested with (conda-forge ffmpeg 9.1, GPL build,
# with libass for captions and libx264) into .ffmpeg/env, without sudo or Homebrew.
# autoclip finds it there on its own. Safe to run again: it does nothing if it is there.
set -euo pipefail
cd "$(dirname "$0")/.."
FF_SPEC="ffmpeg=9.1.0=gpl*"
has_ass() { [ -x "$1" ] && "$1" -hide_banner -filters 2>/dev/null | awk '$2=="ass"{f=1} END{exit !f}'; }
if has_ass .ffmpeg/env/bin/ffmpeg; then
  echo "ffmpeg is already set up in .ffmpeg/env"; exit 0
fi
case "$(uname -s)-$(uname -m)" in
  Darwin-x86_64) plat=osx-64 ;;
  Darwin-arm64)  plat=osx-arm64 ;;
  Linux-x86_64)  plat=linux-64 ;;
  Linux-aarch64|Linux-arm64) plat=linux-aarch64 ;;
  *) echo "unsupported system: $(uname -s) $(uname -m)"; exit 1 ;;
esac
mkdir -p .ffmpeg/tools
mm=.ffmpeg/tools/micromamba
if [ ! -x "$mm" ]; then
  echo "Downloading micromamba ($plat)..."
  curl -fsSL -o "$mm" "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-$plat"
  chmod +x "$mm"
fi
echo "Installing $FF_SPEC from conda-forge into .ffmpeg/env (about 300 MB)..."
MAMBA_ROOT_PREFIX="$PWD/.ffmpeg/mamba" "$mm" create -y -q -p "$PWD/.ffmpeg/env" -c conda-forge "$FF_SPEC"
has_ass .ffmpeg/env/bin/ffmpeg || { echo "ffmpeg has no libass"; exit 1; }
echo "ffmpeg ready: $(.ffmpeg/env/bin/ffmpeg -version | head -1)"
