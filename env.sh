# source this before running anything:  source env.sh
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_here/.venv/bin/activate"
# Isaac Sim on aarch64 (DGX Spark) needs libgomp loaded before anything else
export LD_PRELOAD="${LD_PRELOAD:+$LD_PRELOAD:}/lib/aarch64-linux-gnu/libgomp.so.1"
# accepts the NVIDIA Omniverse/Isaac Sim EULA non-interactively
export OMNI_KIT_ACCEPT_EULA=YES
