# SPDX-License-Identifier: MIT
source "@commonSh@"

GPU_DETECT_BIN="@gpuDetectBin@"
DISPLAY_BIN="@displayBin@"
PROTON_BIN="@protonBin@"
IDLE_INHIBIT_BIN="@idleInhibitBin@"

usage() {
  printf '%s\n' \
    'Usage: uvr-game [--game-dir <path> | --game-dir=<path> | -g <path> | <path>] [-- <extra larp args>]' \
    '' \
    '<path> may be a game directory or a direct path to the target .exe file.' \
    'Environment: UVR_GAME_DIR (default: ./game), UVR_GAME_EXE (executable filename), UVR_INHIBIT_IDLE (1/0).'
}

to_wine_path() {
  local abs
  abs="$(realpath -m "$1")"
  printf 'Z:%s\n' "${abs//\//\\}"
}

validate_cmd_value() {
  local val="$1"
  local label="$2"
  if [[ "$val" == *$'\n'* || "$val" == *$'\r'* || "$val" == *'"'* ]]; then
    printf 'error: %s cannot contain newlines or double quotes\n' "$label" >&2
    return 1
  fi
}

quote_cmd_arg() {
  local arg="$1"
  validate_cmd_value "$arg" "argument" || return 1
  local escaped="${arg//%/%%}"
  local trailing=""
  while [[ "$escaped" == *\\ ]]; do
    escaped="${escaped%?}"
    trailing="${trailing}\\\\"
  done
  printf '"%s%s"' "$escaped" "$trailing"
}

run_pid=""
tail_pid=""
batch_file=""
signal_name=""
signal_exit=0

cleanup_launch() {
  if [[ -n "$run_pid" ]]; then
    kill -TERM "$run_pid" 2>/dev/null || true
    wait "$run_pid" 2>/dev/null || true
    run_pid=""
  fi
  if [[ -n "$tail_pid" ]]; then
    kill -TERM "$tail_pid" 2>/dev/null || true
    wait "$tail_pid" 2>/dev/null || true
    tail_pid=""
  fi
  if [[ -n "$batch_file" ]]; then
    rm -f "$batch_file"
    batch_file=""
  fi
}

has_win11_larp_appdefault() {
  local reg_file="$1"
  [[ -f "$reg_file" ]] || return 1
  awk '
    /^\[/ { inside = (tolower($0) ~ /^\[software\\+wine\\+appdefaults\\+larp\.exe\]/); next }
    inside && tolower($0) ~ /^"version"="win11"/ { found = 1 }
    END { exit found ? 0 : 1 }
  ' "$reg_file"
}

append_pv_paths() {
  local existing="$1"
  shift
  local -a entries=()
  local -A seen=()
  local item abs

  if [[ -n "$existing" ]]; then
    IFS=':' read -r -a entries <<< "$existing"
  fi
  entries+=("$@")

  local -a unique=()
  for item in "${entries[@]}"; do
    [[ -n "$item" ]] || continue
    abs="$(realpath -m "$item")"
    if [[ -z "${seen[$abs]+x}" ]]; then
      seen["$abs"]=1
      unique+=("$abs")
    fi
  done

  local IFS=':'
  printf '%s\n' "${unique[*]}"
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
game_exe="$RESOLVED_GAME_EXE"

state_dir="$(resolve_state_dir)"
data_dir="$(resolve_data_dir "$state_dir")"

export UVR_STATE_DIR="$state_dir"
export UVR_DATA_DIR="$data_dir"
mkdir -p "$state_dir/pfx" "$state_dir/cache" "$state_dir/logs" "$data_dir"

if [[ -n "${UVR_CAPTURE_INTERVAL:-}" ]]; then
  export UVR_CAPTURE_DIR="${UVR_CAPTURE_DIR:-$state_dir/captures}"
  mkdir -p "$UVR_CAPTURE_DIR"
fi

gpu_json="$("$GPU_DETECT_BIN")"
UVR_GPU_VENDOR="$(jq -er '.vendor' <<< "$gpu_json")"
UVR_VULKAN_ICDS="$(jq -er '.vulkanIcds' <<< "$gpu_json")"
UVR_LARP_VARIANT="$(jq -er '.larpVariant' <<< "$gpu_json")"
UVR_LARP_DIR="$(jq -er '.larpDir' <<< "$gpu_json")"
export UVR_GPU_VENDOR UVR_VULKAN_ICDS UVR_LARP_VARIANT UVR_LARP_DIR
export VK_DRIVER_FILES="$UVR_VULKAN_ICDS"
export VK_ICD_FILENAMES="$UVR_VULKAN_ICDS"

while IFS= read -r -d '' key && IFS= read -r -d '' value; do
  export "${key}=${value}"
done < <(jq -j '.env | to_entries[] | .key, "\u0000", (.value | tostring), "\u0000"' <<< "$gpu_json")

larp_exe="$UVR_LARP_DIR/bin/larp.exe"
if [[ ! -f "$larp_exe" ]]; then
  printf 'error: larp.exe not found at %s\n' "$larp_exe" >&2
  exit 1
fi

export WINEPREFIX="${WINEPREFIX:-$state_dir/pfx}"

export LARP_CACHE_DIR="${LARP_CACHE_DIR:-$(to_wine_path "$state_dir/cache")}"
export LARP_DATA_DIR="${LARP_DATA_DIR:-$(to_wine_path "$data_dir")}"
export LARP_DISPLAY_MODE="${LARP_DISPLAY_MODE:-borderless}"

shader_replace_dir="$UVR_LARP_DIR/bin/shader-replace"
if [[ -d "$shader_replace_dir" && -z "${LARP_SHADER_REPLACE:-}" ]]; then
  export LARP_SHADER_REPLACE
  LARP_SHADER_REPLACE="$(to_wine_path "$shader_replace_dir")"
fi

fsr_dir="$UVR_LARP_DIR/bin/fsr"
if [[ -z "${LARP_FSR_PATH:-}" && -f "$fsr_dir/amd_fidelityfx_loader_dx12.dll" ]]; then
  export LARP_FSR_PATH
  LARP_FSR_PATH="$(to_wine_path "$fsr_dir")"
fi

if is_flag_enabled "${LARP_PIPELINE_BLOBS:-1}"; then
  export VKD3D_CONFIG="${VKD3D_CONFIG:-pipeline_library_app_cache}"
fi

if [[ -z "${PULSE_SERVER:-}" && ( -z "${XDG_RUNTIME_DIR:-}" || ! -S "$XDG_RUNTIME_DIR/pulse/native" ) && -S /run/pulse/native ]]; then
  export PULSE_SERVER="unix:/run/pulse/native"
fi

export PRESSURE_VESSEL_FILESYSTEMS_RO
PRESSURE_VESSEL_FILESYSTEMS_RO="$(append_pv_paths "${PRESSURE_VESSEL_FILESYSTEMS_RO:-}" "$game_dir" "$UVR_LARP_DIR")"

rw_paths=("$state_dir" "$data_dir" "$WINEPREFIX")
if [[ -n "${XDG_RUNTIME_DIR:-}" ]]; then
  runtime_abs="$(realpath -m "$XDG_RUNTIME_DIR")"
  if [[ "$runtime_abs" == "$state_dir"/* ]]; then
    rw_paths+=("$runtime_abs")
  fi
fi
export PRESSURE_VESSEL_FILESYSTEMS_RW
PRESSURE_VESSEL_FILESYSTEMS_RW="$(append_pv_paths "${PRESSURE_VESSEL_FILESYSTEMS_RW:-}" "${rw_paths[@]}")"

if [[ "${UVR_NEEDS_WIN11_LARP:-0}" == "1" && -n "${LARP_FSR_PATH:-}" && "${LARP_WIN11:-1}" != "0" ]] \
  && ! has_win11_larp_appdefault "$WINEPREFIX/pfx/user.reg"; then
  if ! "$PROTON_BIN" reg add 'HKCU\Software\Wine\AppDefaults\larp.exe' /v Version /t REG_SZ /d win11 /f >&2; then
    printf 'warning: could not set Windows 11 AppDefault for larp.exe; FSR frame generation may not start\n' >&2
  fi
fi

log_file="$state_dir/logs/play.log"
larp_exe_win="$(to_wine_path "$larp_exe")"
game_exe_win="$(to_wine_path "$game_exe")"
log_win="$(to_wine_path "$log_file")"
validate_cmd_value "$log_win" "log path"

cmd_line=""
for arg in "$larp_exe_win" run "$game_exe_win" --execute "${extra_args[@]}"; do
  quoted="$(quote_cmd_arg "$arg")"
  cmd_line="${cmd_line:+$cmd_line }$quoted"
done

trap cleanup_launch EXIT
trap 'signal_name=INT; signal_exit=130' INT
trap 'signal_name=TERM; signal_exit=143' TERM

batch_file="$(mktemp "$state_dir/cache/launch-XXXXXX.cmd")"
batch_win="$(to_wine_path "$batch_file")"
validate_cmd_value "$batch_win" "batch path"

{
  printf '@echo off\r\n'
  printf 'chcp 65001 >nul\r\n'
  printf '%s > "%s" 2>&1\r\n' "$cmd_line" "${log_win//%/%%}"
  printf 'exit /b %%ERRORLEVEL%%\r\n'
} > "$batch_file"

: > "$log_file"

if [[ -n "$signal_name" ]]; then
  cleanup_launch
  exit "$signal_exit"
fi

if is_flag_enabled "${UVR_INHIBIT_IDLE:-1}"; then
  "$IDLE_INHIBIT_BIN" -- "$DISPLAY_BIN" -- "$PROTON_BIN" cmd /c "$batch_win" &
else
  "$DISPLAY_BIN" -- "$PROTON_BIN" cmd /c "$batch_win" &
fi
run_pid=$!

tail --pid="$run_pid" -n +1 -f "$log_file" &
tail_pid=$!

rc=0
wait "$run_pid" || rc=$?
if [[ -n "$signal_name" ]]; then
  kill -TERM "$run_pid" 2>/dev/null || true
  wait "$run_pid" 2>/dev/null || true
  rc="$signal_exit"
fi
run_pid=""

wait "$tail_pid" 2>/dev/null || true
tail_pid=""

cleanup_launch
exit "$rc"
