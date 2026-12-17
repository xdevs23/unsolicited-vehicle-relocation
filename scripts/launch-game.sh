# SPDX-License-Identifier: MIT
source "@commonSh@"

GPU_DETECT_BIN="@gpuDetectBin@"
DISPLAY_BIN="@displayBin@"
WINE_BIN="@wineBin@"
PE_PREPARE_BIN="@pePrepareBin@"
WINE_CARRIER_DIR="@wineCarrierDir@"
IDLE_INHIBIT_BIN="@idleInhibitBin@"
UNSHARE_BIN="@unshareBin@"
IP_BIN="@ipBin@"
SETPRIV_BIN="@setprivBin@"
BASH_BIN="@bashBin@"
CAGE_BIN="@cageBin@"
HUD_FONT_REGULAR="@hudFontRegular@"
HUD_FONT_BOLD="@hudFontBold@"

usage() {
  printf '%s\n' \
    'Usage: uvr-game [--game-dir <path> | --game-dir=<path> | -g <path> | <path>] [-- <extra title args>]' \
    '' \
    '<path> may be a game directory or a direct path to the target .exe file.' \
    'Environment: UVR_GAME_DIR (default: ./game), UVR_GAME_EXE (executable filename), UVR_INHIBIT_IDLE (1/0).'
}

cli_game_dir=""
extra_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h | --help)
      usage
      exit 0
      ;;
    --game-dir)
      if [[ $# -lt 2 || -z "$2" ]]; then
        printf 'error: --game-dir requires a path\n' >&2
        exit 1
      fi
      cli_game_dir="$2"
      shift 2
      ;;
    --game-dir=*)
      cli_game_dir="${1#--game-dir=}"
      if [[ -z "$cli_game_dir" ]]; then
        printf 'error: --game-dir requires a path\n' >&2
        exit 1
      fi
      shift
      ;;
    -g)
      if [[ $# -lt 2 || -z "$2" ]]; then
        printf 'error: -g requires a path\n' >&2
        exit 1
      fi
      cli_game_dir="$2"
      shift 2
      ;;
    --)
      shift
      extra_args=("$@")
      break
      ;;
    -*)
      extra_args=("$@")
      break
      ;;
    *)
      if [[ -z "$cli_game_dir" ]]; then
        cli_game_dir="$1"
        shift
      else
        extra_args=("$@")
        break
      fi
      ;;
  esac
done

resolve_game_target "${cli_game_dir:-${UVR_GAME_DIR:-$PWD/game}}" "${UVR_GAME_EXE:-}"
game_dir="$RESOLVED_GAME_DIR"
game_exe_name="$RESOLVED_GAME_EXE_NAME"

state_dir="$(resolve_state_dir)"
data_dir="$(resolve_data_dir "$state_dir")"
staging_dir="$state_dir/staging"

export UVR_GAME_DIR="$game_dir"
export UVR_STATE_DIR="$state_dir"
export UVR_DATA_DIR="$data_dir"
managed_prefix="$state_dir/wine-prefix"
scratch_dir="$state_dir/scratch"
mkdir -p "$managed_prefix" "$state_dir/logs" "$staging_dir" "$data_dir" "$data_dir/storage" "$scratch_dir"

if [[ -n "${UVR_CAPTURE_INTERVAL:-}" ]]; then
  export UVR_CAPTURE_DIR="${UVR_CAPTURE_DIR:-$state_dir/captures}"
  mkdir -p "$UVR_CAPTURE_DIR"
fi

gpu_json="$("$GPU_DETECT_BIN")"
UVR_GPU_VENDOR="$(jq -er '.vendor' <<< "$gpu_json")"
UVR_VULKAN_ICDS="$(jq -er '.vulkanIcds' <<< "$gpu_json")"
export UVR_GPU_VENDOR UVR_VULKAN_ICDS
export VK_DRIVER_FILES="$UVR_VULKAN_ICDS"
export VK_ICD_FILENAMES="$UVR_VULKAN_ICDS"

while IFS= read -r -d '' key && IFS= read -r -d '' value; do
  export "${key}=${value}"
done < <(jq -j '.env | to_entries[] | .key, "\u0000", (.value | tostring), "\u0000"' <<< "$gpu_json")

wine_carrier_dir="${UVR_WINE_CARRIER_DIR:-$WINE_CARRIER_DIR}"

"$PE_PREPARE_BIN" \
  --game-dir "$game_dir" \
  --exe "$game_exe_name" \
  --shim-dir "$wine_carrier_dir/shims" \
  --staging-dir "$staging_dir"

export UVR_TRACE_LOG="${UVR_TRACE_LOG:-$state_dir/logs/runtime-trace.log}"
export UVR_WINE_CARRIER_DIR="$wine_carrier_dir"
export UVR_HUD_FONT="${UVR_HUD_FONT:-$HUD_FONT_REGULAR}"
export UVR_HUD_FONT_BOLD="${UVR_HUD_FONT_BOLD:-$HUD_FONT_BOLD}"
export WINEPREFIX="${WINEPREFIX:-$managed_prefix}"
mkdir -p "$WINEPREFIX/dosdevices"

ensure_dosdevice_link() {
  local target="$1"
  local link_path="$WINEPREFIX/dosdevices/$2"
  if [[ "${WINEPREFIX%/}" == "${managed_prefix%/}" ]] || [[ ! -e "$link_path" && ! -L "$link_path" ]]; then
    ln -sfn "$target" "$link_path"
  fi
}

ensure_dosdevice_link "$staging_dir" "g:"
ensure_dosdevice_link "$staging_dir" "d:"
ensure_dosdevice_link "$scratch_dir" "t:"
ensure_dosdevice_link "$data_dir/storage" "p:"

if [[ -z "${PIPEWIRE_RUNTIME_DIR:-}" && ( -z "${XDG_RUNTIME_DIR:-}" || ! -S "$XDG_RUNTIME_DIR/pipewire-0" ) && -S /run/pipewire/pipewire-0 ]]; then
  export PIPEWIRE_RUNTIME_DIR="/run/pipewire"
fi
if [[ -z "${PULSE_SERVER:-}" && ( -z "${XDG_RUNTIME_DIR:-}" || ! -S "$XDG_RUNTIME_DIR/pulse/native" ) && -S /run/pulse/native ]]; then
  export PULSE_SERVER="unix:/run/pulse/native"
fi

staged_exe="$staging_dir/$game_exe_name"
cd "$staging_dir"

has_only_loopback_net() {
  local net_dir="/sys/class/net"
  [[ -d "$net_dir" ]] || return 1
  local -a entries=()
  mapfile -d '' -t entries < <(find "$net_dir" -mindepth 1 -maxdepth 1 -printf '%f\0')
  [[ "${#entries[@]}" -eq 1 && "${entries[0]}" == "lo" ]]
}

net_init="$(cat <<'EOF'
set -euo pipefail; ip_bin="$1"; shift; "$ip_bin" link set lo up && exec "$@"
EOF
)"
if [[ "$EUID" -eq 0 ]]; then
  net_cmd=(
    "$UNSHARE_BIN" --net -- "$BASH_BIN" -c "$net_init"
    _ "$IP_BIN" "$WINE_BIN" "$staged_exe" "${extra_args[@]}"
  )
elif is_flag_enabled "${UVR_NET_PREISOLATED:-0}" && has_only_loopback_net; then
  net_cmd=("$WINE_BIN" "$staged_exe" "${extra_args[@]}")
else
  net_cmd=(
    "$UNSHARE_BIN" --user --map-current-user --keep-caps --net -- "$BASH_BIN" -c "$net_init"
    _ "$IP_BIN" "$SETPRIV_BIN" --inh-caps=-all --ambient-caps=-all -- "$WINE_BIN" "$staged_exe" "${extra_args[@]}"
  )
fi

wine_wayland_init="$(cat <<'EOF'
set -euo pipefail
cage_bin="$1"
wine_wayland_dir="$2"
shift 2
if [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
  export UVR_WAYLAND_DISPLAY="$WAYLAND_DISPLAY"
  export UVR_XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-}"
  if [[ -z "${PIPEWIRE_RUNTIME_DIR:-}" && -n "${XDG_RUNTIME_DIR:-}" && -S "$XDG_RUNTIME_DIR/pipewire-0" ]]; then
    export PIPEWIRE_RUNTIME_DIR="$XDG_RUNTIME_DIR"
  fi
  if [[ -z "${PULSE_SERVER:-}" && -n "${XDG_RUNTIME_DIR:-}" && -S "$XDG_RUNTIME_DIR/pulse/native" ]]; then
    export PULSE_SERVER="unix:$XDG_RUNTIME_DIR/pulse/native"
  fi
  mkdir -p "$wine_wayland_dir"
  chmod 700 "$wine_wayland_dir"
  exec env -u DISPLAY \
    WAYLAND_DISPLAY= \
    "XDG_RUNTIME_DIR=$wine_wayland_dir" \
    WLR_BACKENDS=headless \
    WLR_RENDERER=pixman \
    WLR_LIBINPUT_NO_DEVICES=1 \
    "$cage_bin" -- "$@"
fi
exec "$@"
EOF
)"

launch_cmd=("${net_cmd[@]}")
if is_flag_enabled "${UVR_WINE_HEADLESS_WAYLAND:-1}"; then
  launch_cmd=(
    "$BASH_BIN" -c "$wine_wayland_init"
    _ "$CAGE_BIN" "$state_dir/wine-wayland" "${net_cmd[@]}"
  )
fi

if is_flag_enabled "${UVR_INHIBIT_IDLE:-1}"; then
  exec "$IDLE_INHIBIT_BIN" -- "$DISPLAY_BIN" -- "${launch_cmd[@]}"
fi

exec "$DISPLAY_BIN" -- "${launch_cmd[@]}"
