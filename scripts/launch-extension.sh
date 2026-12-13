# SPDX-License-Identifier: MIT
source "@commonSh@"

GAMEPAD_HOST_BIN="@gamepadHostBin@"
IDLE_INHIBIT_BIN="@idleInhibitBin@"

if [[ $# -lt 3 ]]; then
  printf 'error: expected <project_dir> <vm_dir> <data_dir>\n' >&2
  exit 1
fi

project_dir="$1"
vm_dir="$2"
data_dir="$3"

if [[ -z "$project_dir" || -z "$vm_dir" || -z "$data_dir" ]]; then
  printf 'error: project_dir, vm_dir, and data_dir must be non-empty\n' >&2
  exit 1
fi

if [[ -n "${UVR_GAME_EXE:-}" ]]; then
  validate_game_exe_name "$UVR_GAME_EXE"
fi

host_game_dir="$(realpath -m "${UVR_GAME_DIR:-$project_dir/game}")"
host_cache_dir="$(resolve_state_dir)"
host_data_dir="$(resolve_data_dir "$host_cache_dir")"
mkdir -p "$host_data_dir" "$host_cache_dir"

token_file="$data_dir/gamepad-token"
log_file="$vm_dir/gamepad-host.log"
fifo_dir="$(mktemp -d "$vm_dir/gamepad-fifo.XXXXXX")"
fifo="$fifo_dir/port.fifo"

cleanup() {
  rm -rf "$fifo_dir"
}
trap cleanup EXIT

(
  umask 077
  : >>"$log_file"
)

mkfifo -m 600 "$fifo"

setsid "$GAMEPAD_HOST_BIN" \
  --create-token-file "$token_file" \
  --vm-dir "$vm_dir" \
  --port-fd 3 \
  </dev/null 3>"$fifo" >>"$log_file" 2>&1 &

port=""
IFS= read -r port <"$fifo" || true

if is_flag_enabled "${UVR_INHIBIT_IDLE:-1}"; then
  idle_log_file="$vm_dir/idle-inhibit.log"
  (
    umask 077
    : >>"$idle_log_file"
  )
  setsid "$IDLE_INHIBIT_BIN" \
    --vm-dir "$vm_dir" \
    </dev/null >>"$idle_log_file" 2>&1 &
fi

if [[ -d "$host_game_dir" ]]; then
  printf 'rule\timmutable\t/var/lib/uvr/game\t%s\n' "$host_game_dir"
  printf 'env\tUVR_GAME_DIR\t/var/lib/uvr/game\n'
  printf 'env\tUVR_GAME_MOUNT_IMMUTABLE\t1\n'
  if [[ -n "${UVR_GAME_EXE:-}" ]]; then
    printf 'env\tUVR_GAME_EXE\t%s\n' "$UVR_GAME_EXE"
  fi
fi
printf 'share\t%s\t/var/lib/uvr/data\trw\t/var/lib/uvr/data\n' "$host_data_dir"
printf 'env\tUVR_DATA_DIR\t/var/lib/uvr/data\n'
printf 'share\t%s\t/var/cache/uvr\trw\t/var/cache/uvr\n' "$host_cache_dir"
printf 'env\tUVR_STATE_DIR\t/var/cache/uvr\n'
printf 'env\tUVR_INHIBIT_IDLE\t0\n'

if [[ "$port" =~ ^[1-9][0-9]*$ ]]; then
  printf 'env\tUVR_GAMEPAD_VSOCK_PORT\t%s\n' "$port"
else
  printf 'warning: gamepad host bridge did not bind vsock; continuing without gamepad forwarding\n' >>"$log_file"
fi
