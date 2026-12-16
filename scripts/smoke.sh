# SPDX-License-Identifier: MIT
source "@commonSh@"

GPU_DETECT_BIN="@gpuDetectBin@"
DISPLAY_BIN="@displayBin@"
WINE_BIN="@wineBin@"
WINESERVER_BIN="@wineserverBin@"
WINE_CARRIER_DIR="@wineCarrierDir@"
WINE_PROBE_EXE="@wineProbeExe@"

run_headless_display() {
  if [[ -n "${WAYLAND_DISPLAY:-}" ]] && ! has_wayland_socket; then
    env -u DISPLAY "$DISPLAY_BIN" -- "$@"
  else
    env -u WAYLAND_DISPLAY -u DISPLAY "$DISPLAY_BIN" -- "$@"
  fi
}

verify_png_non_blank() {
  local png_path="$1"
  local info dims colors width height

  if [[ ! -s "$png_path" ]]; then
    printf 'error: captured PNG missing or empty: %s\n' "$png_path" >&2
    return 1
  fi

  info="$(magick identify -format '%wx%h %k\n' "$png_path")"
  read -r dims colors <<< "$info"
  IFS='x' read -r width height <<< "$dims"

  if [[ -z "$width" || -z "$height" || "$width" -le 0 || "$height" -le 0 ]]; then
    printf 'error: unexpected PNG dimensions: %s\n' "$info" >&2
    return 1
  fi
  if [[ -z "$colors" || "$colors" -lt 2 ]]; then
    printf 'error: captured PNG %s is uniform/blank (distinct colors: %s)\n' "$dims" "${colors:-0}" >&2
    return 1
  fi

  printf '%s (%s distinct colors)\n' "$dims" "$colors"
}

vkcube_pid=""
drain_pid=""
vkcube_work_dir=""
cleanup_vkcube() {
  if [[ -n "$vkcube_pid" ]]; then
    kill "$vkcube_pid" 2>/dev/null || true
    wait "$vkcube_pid" 2>/dev/null || true
    vkcube_pid=""
  fi
  if [[ -n "$drain_pid" ]]; then
    kill "$drain_pid" 2>/dev/null || true
    wait "$drain_pid" 2>/dev/null || true
    drain_pid=""
  fi
  if [[ -n "$vkcube_work_dir" ]]; then
    rm -rf "$vkcube_work_dir"
    vkcube_work_dir=""
  fi
}

if [[ "${1:-}" == "--capture-vkcube" ]]; then
  capture_png="${2:?missing output PNG path}"
  vkcube_work_dir="$(mktemp -d "${TMPDIR:-/tmp}/uvr-smoke-vkcube.XXXXXX")"
  fifo="$vkcube_work_dir/vkcube.fifo"
  mkfifo "$fifo"

  trap cleanup_vkcube EXIT

  vkcube --wsi wayland > "$fifo" 2>&1 &
  vkcube_pid=$!

  exec 3< "$fifo"
  gpu_line=""
  while IFS= read -r -t 15 -u 3 line; do
    if [[ "$line" == *"Selected GPU"* ]]; then
      gpu_line="$line"
      break
    fi
  done

  cat <&3 >/dev/null &
  drain_pid=$!
  exec 3<&-

  if [[ -z "$gpu_line" ]]; then
    printf 'error: vkcube did not report a selected GPU within timeout\n' >&2
    exit 1
  fi
  printf 'vkcube: %s\n' "$gpu_line"

  captured_info=""
  for _ in $(seq 1 30); do
    if ! kill -0 "$vkcube_pid" 2>/dev/null; then
      break
    fi
    if grim "$capture_png" 2>/dev/null; then
      if captured_info="$(verify_png_non_blank "$capture_png" 2>/dev/null)"; then
        break
      fi
    fi
  done

  if [[ -z "$captured_info" ]]; then
    verify_png_non_blank "$capture_png"
    exit 1
  fi

  cleanup_vkcube
  printf 'capture: %s (%s)\n' "$capture_png" "$captured_info"
  exit 0
fi

if [[ "${1:-}" == "--check-wine" ]]; then
  if ! has_wayland_socket; then
    printf 'error: headless Wayland socket missing inside display adapter (WAYLAND_DISPLAY=%s, XDG_RUNTIME_DIR=%s)\n' \
      "${WAYLAND_DISPLAY:-<unset>}" "${XDG_RUNTIME_DIR:-<unset>}" >&2
    exit 1
  fi

  if [[ ! -c /dev/ntsync || ! -r /dev/ntsync || ! -w /dev/ntsync ]]; then
    printf 'error: /dev/ntsync is missing or inaccessible\n' >&2
    exit 1
  fi

  export UVR_WINE_CARRIER_DIR="$WINE_CARRIER_DIR"
  export WINEPREFIX="${WINEPREFIX:-$(resolve_state_dir)/wine-prefix}"
  mkdir -p "$WINEPREFIX"

  probe_log="$(mktemp "${TMPDIR:-/tmp}/uvr-smoke-wine-probe.XXXXXX")"
  cleanup_wineserver() {
    "$WINESERVER_BIN" -k 2>/dev/null || true
    rm -f "$probe_log"
  }
  trap cleanup_wineserver EXIT
  "$WINESERVER_BIN" -k 2>/dev/null || true
  "$WINESERVER_BIN" -p60 </dev/null >/dev/null 2>&1

  wine_version="$("$WINE_BIN" --version)"
  printf 'wine: %s\n' "$wine_version"

  set +e
  "$WINE_BIN" "$WINE_PROBE_EXE" > "$probe_log" 2>&1
  probe_rc=$?
  set -e
  cleaned_out="$(tr -d '\r' < "$probe_log")"
  printf '%s\n' "$cleaned_out"

  if [[ "$probe_rc" -ne 0 ]]; then
    printf 'error: Wine probe exited with status %d\n' "$probe_rc" >&2
    exit "$probe_rc"
  fi
  if ! printf '%s\n' "$cleaned_out" | grep -Eq '^uvr-carrier: abi=[0-9]+ modules=[0-9]+$'; then
    printf 'error: Wine probe did not report healthy uvr-carrier output\n' >&2
    exit 1
  fi
  if ! printf '%s\n' "$cleaned_out" | grep -Eq '^wine-wayland: active [1-9][0-9]*x[1-9][0-9]*$'; then
    printf 'error: Wine probe did not activate native Wayland driver (WAYLAND_DISPLAY=%s)\n' "$WAYLAND_DISPLAY" >&2
    exit 1
  fi

  server_lock="/tmp/.wine-$(id -u)/server-$(printf '%x-%x' "$(stat -c '%d' "$WINEPREFIX")" "$(stat -c '%i' "$WINEPREFIX")")/lock"
  ws_pid=""
  ntsync_dev_fds=0
  ntsync_obj_fds=0
  for pid_dir in /proc/[0-9]*; do
    comm=""
    { read -r comm < "$pid_dir/comm"; } 2>/dev/null || continue
    [[ "$comm" == "wineserver" ]] || continue
    matched_lock=0
    dev_fds=0
    obj_fds=0
    while IFS= read -r fd_target; do
      case "$fd_target" in
        "$server_lock") matched_lock=1 ;;
        /dev/ntsync) dev_fds=$((dev_fds + 1)) ;;
        anon_inode:ntsync) obj_fds=$((obj_fds + 1)) ;;
      esac
    done < <(find "$pid_dir/fd" -maxdepth 1 -type l -exec readlink {} + 2>/dev/null || true)
    if [[ "$matched_lock" -eq 1 ]]; then
      ws_pid="${pid_dir#/proc/}"
      ntsync_dev_fds="$dev_fds"
      ntsync_obj_fds="$obj_fds"
      break
    fi
  done
  if [[ -z "$ws_pid" ]]; then
    printf 'error: wineserver process not found for prefix %s (%s)\n' "$WINEPREFIX" "$server_lock" >&2
    exit 1
  fi

  if [[ "$ntsync_dev_fds" -lt 1 || "$ntsync_obj_fds" -lt 1 ]]; then
    printf 'error: wineserver (pid=%s) is not using /dev/ntsync (device_fds=%d, object_fds=%d)\n' \
      "$ws_pid" "$ntsync_dev_fds" "$ntsync_obj_fds" >&2
    exit 1
  fi
  printf 'ntsync: active (wineserver pid=%s, /dev/ntsync=%d, anon_inode:ntsync=%d)\n' \
    "$ws_pid" "$ntsync_dev_fds" "$ntsync_obj_fds"
  cleanup_wineserver
  exit 0
fi

state_dir="$(resolve_state_dir)"
capture_dir="${UVR_CAPTURE_DIR:-$state_dir/captures}"
capture_png="$capture_dir/smoke-vkcube.png"
mkdir -p "$state_dir/logs" "$capture_dir"

printf '=== 1. GPU detection ===\n'
gpu_json="$("$GPU_DETECT_BIN")"
UVR_GPU_VENDOR="$(jq -er '.vendor' <<< "$gpu_json")"
pci_vendor_id="$(jq -er '.pciVendorId' <<< "$gpu_json")"
pci_device="$(jq -r '.pciDevice' <<< "$gpu_json")"
UVR_VULKAN_ICDS="$(jq -er '.vulkanIcds' <<< "$gpu_json")"
export UVR_GPU_VENDOR UVR_VULKAN_ICDS
export VK_DRIVER_FILES="$UVR_VULKAN_ICDS"
export VK_ICD_FILENAMES="$UVR_VULKAN_ICDS"

while IFS= read -r -d '' key && IFS= read -r -d '' value; do
  export "${key}=${value}"
done < <(jq -j '.env | to_entries[] | .key, "\u0000", (.value | tostring), "\u0000"' <<< "$gpu_json")

printf 'vendor: %s (%s%s)\n' "$UVR_GPU_VENDOR" "$pci_vendor_id" "${pci_device:+, device $pci_device}"
printf 'vulkan ICD: %s\n' "$UVR_VULKAN_ICDS"

printf '\n=== 2. Vulkan hardware verification ===\n'
vulkan_summary="$(env -u DISPLAY -u WAYLAND_DISPLAY vulkaninfo --summary 2>&1)"
printf '%s\n' "$vulkan_summary" | awk '/^Devices:/{flag=1} flag'

if printf '%s\n' "$vulkan_summary" | grep -qi 'llvmpipe'; then
  printf 'error: vulkaninfo reported llvmpipe instead of hardware GPU\n' >&2
  exit 1
fi
if ! printf '%s\n' "$vulkan_summary" | awk -v expected="${pci_vendor_id,,}" '
  /^GPU[0-9]+:/ {
    if (matched_vendor && matched_hw) found = 1
    matched_vendor = 0
    matched_hw = 0
    next
  }
  /vendorID[[:space:]]*=/ {
    if (tolower($NF) == expected) matched_vendor = 1
  }
  /deviceType[[:space:]]*=/ {
    if ($NF ~ /^PHYSICAL_DEVICE_TYPE_(DISCRETE|INTEGRATED)_GPU$/) matched_hw = 1
  }
  END {
    if (matched_vendor && matched_hw) found = 1
    exit found ? 0 : 1
  }
'; then
  printf 'error: vulkaninfo did not report a hardware GPU matching vendor %s (%s)\n' \
    "$UVR_GPU_VENDOR" "$pci_vendor_id" >&2
  exit 1
fi

export UVR_STATE_DIR="$state_dir"

printf '\n=== 3. Wayland + vkcube + grim frame capture ===\n'
run_headless_display "$0" --capture-vkcube "$capture_png"

printf '\n=== 4. Wine + ntsync + uvr-wine-carrier inside headless cage ===\n'
run_headless_display "$0" --check-wine

printf '\nSmoke check passed.\n'
