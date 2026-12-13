# SPDX-License-Identifier: MIT
source "@commonSh@"

capture_pid=""
app_pid=""
child_pid=""
capture_tmp_file=""

validate_capture_settings() {
  local interval="$1"
  local max_frames="${2:-}"

  if [[ ! "$interval" =~ ^[0-9]+(\.[0-9]+)?$ || ! "$interval" =~ [1-9] ]]; then
    printf 'error: UVR_CAPTURE_INTERVAL must be a positive number (got %q)\n' "$interval" >&2
    return 1
  fi
  if [[ -n "$max_frames" && ! "$max_frames" =~ ^[1-9][0-9]*$ ]]; then
    printf 'error: UVR_CAPTURE_MAX_FRAMES must be a positive integer (got %q)\n' "$max_frames" >&2
    return 1
  fi
}

cleanup_capture() {
  if [[ -n "$capture_pid" ]]; then
    kill -TERM "$capture_pid" 2>/dev/null || true
    wait "$capture_pid" 2>/dev/null || true
    capture_pid=""
  fi
}

terminate_session() {
  local sig="$1"
  local exit_code="$2"
  if [[ -n "$app_pid" ]]; then
    kill "-$sig" "$app_pid" 2>/dev/null || true
    wait "$app_pid" 2>/dev/null || true
    app_pid=""
  fi
  cleanup_capture
  exit "$exit_code"
}

handle_int() {
  terminate_session INT 130
}

handle_term() {
  terminate_session TERM 143
}

stop_capture_loop() {
  if [[ -n "$child_pid" ]]; then
    kill "$child_pid" 2>/dev/null || true
    wait "$child_pid" 2>/dev/null || true
    child_pid=""
  fi
  if [[ -n "$capture_tmp_file" ]]; then
    rm -f "$capture_tmp_file"
  fi
  exit 0
}

run_capture_loop() {
  local capture_dir="$1"
  local interval="$2"
  local max_frames="$3"
  local frame=0 dest old_frame

  capture_tmp_file="$capture_dir/.frame-tmp.$BASHPID.png"
  trap stop_capture_loop TERM INT EXIT

  while true; do
    grim "$capture_tmp_file" 2>/dev/null &
    child_pid=$!
    if wait "$child_pid"; then
      child_pid=""
      frame=$((frame + 1))
      dest="$capture_dir/frame-$(printf '%06d' "$frame").png"
      mv -f "$capture_tmp_file" "$dest"
      if [[ -n "$max_frames" && "$frame" -gt "$max_frames" ]]; then
        old_frame=$((frame - max_frames))
        rm -f "$capture_dir/frame-$(printf '%06d' "$old_frame").png"
      fi
    else
      child_pid=""
      rm -f "$capture_tmp_file"
    fi

    sleep "$interval" &
    child_pid=$!
    wait "$child_pid" || break
    child_pid=""
  done
}

run_headless_capture() {
  local interval="$1"
  local max_frames="$2"
  shift 2

  validate_capture_settings "$interval" "$max_frames"

  local capture_dir="${UVR_CAPTURE_DIR:-$(resolve_state_dir)/captures}"
  mkdir -p "$capture_dir"

  trap cleanup_capture EXIT
  trap handle_int INT
  trap handle_term TERM

  (run_capture_loop "$capture_dir" "$interval" "$max_frames") &
  capture_pid=$!

  "$@" &
  app_pid=$!

  local rc=0
  wait "$app_pid" || rc=$?
  app_pid=""
  cleanup_capture
  return "$rc"
}

inside_headless=0
if [[ "${1:-}" == "--inside-headless" ]]; then
  inside_headless=1
  shift
fi
if [[ "${1:-}" == "--" ]]; then
  shift
fi

if [[ $# -eq 0 ]]; then
  printf 'error: uvr-display requires a command to execute\n' >&2
  exit 1
fi

if [[ "$inside_headless" -eq 1 ]]; then
  run_headless_capture "${UVR_CAPTURE_INTERVAL:-}" "${UVR_CAPTURE_MAX_FRAMES:-}" "$@"
  exit $?
fi

has_wayland_socket() {
  local display="${WAYLAND_DISPLAY:-}"
  [[ -n "$display" ]] || return 1

  local sock
  if [[ "$display" == /* ]]; then
    sock="$display"
  else
    [[ -n "${XDG_RUNTIME_DIR:-}" ]] || return 1
    sock="${XDG_RUNTIME_DIR%/}/$display"
  fi
  [[ -S "$sock" ]]
}

has_x11_display() {
  local display="${DISPLAY:-}"
  [[ -n "$display" ]] || return 1

  if [[ "$display" =~ ^(unix)?:([0-9]+)(\.[0-9]+)?$ ]]; then
    [[ -S "/tmp/.X11-unix/X${BASH_REMATCH[2]}" ]]
    return
  fi

  [[ "$display" =~ ^[^:]+:[0-9]+(\.[0-9]+)?$ ]]
}

if has_wayland_socket; then
  export PROTON_ENABLE_WAYLAND="${PROTON_ENABLE_WAYLAND:-1}"
  if [[ "$PROTON_ENABLE_WAYLAND" != "0" ]]; then
    unset DISPLAY
  fi
  exec "$@"
fi

if has_x11_display; then
  unset WAYLAND_DISPLAY
  exec "$@"
fi

if [[ -n "${WAYLAND_DISPLAY:-}" || -n "${DISPLAY:-}" ]]; then
  printf 'warning: display socket not found (WAYLAND_DISPLAY=%s, DISPLAY=%s); falling back to headless cage\n' \
    "${WAYLAND_DISPLAY:-<unset>}" "${DISPLAY:-<unset>}" >&2
fi

unset WAYLAND_DISPLAY DISPLAY

if [[ -n "${UVR_CAPTURE_INTERVAL:-}" ]]; then
  validate_capture_settings "$UVR_CAPTURE_INTERVAL" "${UVR_CAPTURE_MAX_FRAMES:-}"
fi

if [[ -z "${XDG_RUNTIME_DIR:-}" || ! -d "${XDG_RUNTIME_DIR:-}" || ! -w "${XDG_RUNTIME_DIR:-}" ]]; then
  state_dir="$(resolve_state_dir)"
  runtime_dir="$state_dir/wayland-runtime"
  mkdir -p "$runtime_dir"
  chmod 700 "$runtime_dir"
  export XDG_RUNTIME_DIR="$runtime_dir"
fi

export PROTON_ENABLE_WAYLAND="${PROTON_ENABLE_WAYLAND:-1}"
export WLR_BACKENDS="headless"
export WLR_LIBINPUT_NO_DEVICES="1"
export WLR_RENDERER="${UVR_WLR_RENDERER:-vulkan}"

if [[ -n "${UVR_CAPTURE_INTERVAL:-}" ]]; then
  exec cage -- "$0" --inside-headless -- "$@"
fi

exec cage -- "$@"
