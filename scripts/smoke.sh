# SPDX-License-Identifier: MIT
source "@commonSh@"

GPU_DETECT_BIN="@gpuDetectBin@"
DISPLAY_BIN="@displayBin@"
PROTON_BIN="@protonBin@"

to_wine_path() {
  local abs
  abs="$(realpath -m "$1")"
  printf 'Z:%s\n' "${abs//\//\\}"
}

run_headless_display() {
  if [[ -n "${WAYLAND_DISPLAY:-}" && ! -S "$WAYLAND_DISPLAY" && ( -z "${XDG_RUNTIME_DIR:-}" || ! -S "${XDG_RUNTIME_DIR%/}/$WAYLAND_DISPLAY" ) ]]; then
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

if [[ "${1:-}" == "--check-proton" ]]; then
  if [[ -z "${WAYLAND_DISPLAY:-}" || -z "${XDG_RUNTIME_DIR:-}" ]]; then
    printf 'error: headless Wayland environment missing inside display adapter\n' >&2
    exit 1
  fi
  wayland_sock="$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY"
  if [[ ! -S "$wayland_sock" ]]; then
    printf 'error: Wayland socket not found at %s\n' "$wayland_sock" >&2
    exit 1
  fi

  set +e
  proton_out="$("$PROTON_BIN" cmd /c 'echo proton-ok & echo WINE_GRAPHICS_DRIVER=%WINE_GRAPHICS_DRIVER%' 2>&1)"
  proton_rc=$?
  set -e
  printf '%s\n' "$proton_out" | tail -n 15

  if [[ "$proton_rc" -ne 0 ]]; then
    printf 'error: Proton exited with status %d\n' "$proton_rc" >&2
    exit "$proton_rc"
  fi
  cleaned_out="$(printf '%s\n' "$proton_out" | tr -d '\r')"
  if ! printf '%s\n' "$cleaned_out" | grep -Eq '^proton-ok[[:space:]]*$'; then
    printf 'error: Proton command did not output proton-ok\n' >&2
    exit 1
  fi
  if ! printf '%s\n' "$cleaned_out" | grep -Eq '^WINE_GRAPHICS_DRIVER=wayland[[:space:]]*$'; then
    printf 'error: GE-Proton did not activate the Wayland driver (WAYLAND_DISPLAY=%s)\n' "$WAYLAND_DISPLAY" >&2
    exit 1
  fi

  larp_exe="${UVR_LARP_DIR:?missing UVR_LARP_DIR}/bin/larp.exe"
  help_log="${UVR_STATE_DIR:?missing UVR_STATE_DIR}/logs/smoke-larp-help.txt"
  mkdir -p "$UVR_STATE_DIR/cache" "$UVR_STATE_DIR/logs"
  rm -f "$help_log"

  larp_exe_win="$(to_wine_path "$larp_exe")"
  help_log_win="$(to_wine_path "$help_log")"
  help_batch="$(mktemp "$UVR_STATE_DIR/cache/smoke-larp-help-XXXXXX.cmd")"
  trap 'rm -f "$help_batch"' EXIT
  printf '@echo off\r\nchcp 65001 >nul\r\n"%s" --help > "%s" 2>&1\r\nexit /b %%ERRORLEVEL%%\r\n' \
    "${larp_exe_win//%/%%}" "${help_log_win//%/%%}" > "$help_batch"
  help_batch_win="$(to_wine_path "$help_batch")"

  set +e
  larp_proton_out="$("$PROTON_BIN" cmd /c "$help_batch_win" 2>&1)"
  larp_rc=$?
  set -e
  rm -f "$help_batch"
  trap - EXIT

  if [[ "$larp_rc" -ne 0 ]]; then
    printf '%s\n' "$larp_proton_out" | tail -n 15 >&2
    if [[ -s "$help_log" ]]; then
      cat "$help_log" >&2
    fi
    printf 'error: larp.exe --help exited with status %d\n' "$larp_rc" >&2
    exit "$larp_rc"
  fi
  if [[ ! -s "$help_log" ]] || ! tr -d '\r' < "$help_log" | grep -Fq 'Usage: larp.exe'; then
    printf 'error: larp.exe --help did not output expected usage text to %s\n' "$help_log" >&2
    if [[ -s "$help_log" ]]; then
      cat "$help_log" >&2
    fi
    exit 1
  fi
  printf 'larp.exe --help: %s\n' "$(tr -d '\r' < "$help_log" | grep -Fm1 'Usage: larp.exe')"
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
UVR_LARP_VARIANT="$(jq -er '.larpVariant' <<< "$gpu_json")"
UVR_LARP_DIR="$(jq -er '.larpDir' <<< "$gpu_json")"
export UVR_GPU_VENDOR UVR_VULKAN_ICDS UVR_LARP_VARIANT UVR_LARP_DIR
export VK_DRIVER_FILES="$UVR_VULKAN_ICDS"
export VK_ICD_FILENAMES="$UVR_VULKAN_ICDS"

while IFS= read -r -d '' key && IFS= read -r -d '' value; do
  export "${key}=${value}"
done < <(jq -j '.env | to_entries[] | .key, "\u0000", (.value | tostring), "\u0000"' <<< "$gpu_json")

printf 'vendor: %s (%s%s)\n' "$UVR_GPU_VENDOR" "$pci_vendor_id" "${pci_device:+, device $pci_device}"
printf 'larp variant: %s (%s)\n' "$UVR_LARP_VARIANT" "$UVR_LARP_DIR"
printf 'vulkan ICD: %s\n' "$UVR_VULKAN_ICDS"

printf '\n=== 2. Vulkan hardware verification ===\n'
vulkan_summary="$(vulkaninfo --summary 2>&1)"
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
export PRESSURE_VESSEL_FILESYSTEMS_RO="${PRESSURE_VESSEL_FILESYSTEMS_RO:+$PRESSURE_VESSEL_FILESYSTEMS_RO:}$UVR_LARP_DIR"
export PRESSURE_VESSEL_FILESYSTEMS_RW="${PRESSURE_VESSEL_FILESYSTEMS_RW:+$PRESSURE_VESSEL_FILESYSTEMS_RW:}$state_dir"

printf '\n=== 3. Wayland + vkcube + grim frame capture ===\n'
run_headless_display "$0" --capture-vkcube "$capture_png"

printf '\n=== 4. Proton (umu-run + GE-Proton inside headless cage) ===\n'
run_headless_display "$0" --check-proton

printf '\nSmoke check passed.\n'
