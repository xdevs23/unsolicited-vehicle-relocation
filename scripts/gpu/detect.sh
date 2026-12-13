# SPDX-License-Identifier: MIT
GPU_VENDORS_DIR="@gpuVendorsDir@"
LARP_RELEASES_DIR="@larpReleasesDir@"

join_with() {
  local sep="$1"
  shift
  local first=1 item
  for item in "$@"; do
    if [[ "$first" -eq 1 ]]; then
      printf '%s' "$item"
      first=0
    else
      printf '%s%s' "$sep" "$item"
    fi
  done
}

is_discrete_card() {
  local class_id="$1"
  local boot_vga="$2"
  local total_cards="$3"

  if [[ "$class_id" == 0x0302* ]]; then
    return 0
  fi
  if [[ "$total_cards" -gt 1 && "$boot_vga" == "0" ]]; then
    return 0
  fi
  return 1
}

find_hardware_vulkan_icds() {
  local vendor_bin="$1"
  local action="$2"
  local pattern_output
  if ! pattern_output="$("$vendor_bin" "$action")"; then
    printf 'error: vendor script %s failed for action %s\n' "$vendor_bin" "$action" >&2
    return 1
  fi

  local -a patterns=()
  if [[ -n "$pattern_output" ]]; then
    mapfile -t patterns <<< "$pattern_output"
  fi
  if [[ "${#patterns[@]}" -eq 0 ]]; then
    return 2
  fi

  local -a search_dirs=(
    "/run/opengl-driver/share/vulkan/icd.d"
    "/run/opengl-driver-32/share/vulkan/icd.d"
  )
  local xdg_data_home="${XDG_DATA_HOME:-${HOME:+$HOME/.local/share}}"
  if [[ -n "$xdg_data_home" ]]; then
    search_dirs+=("$xdg_data_home/vulkan/icd.d")
  fi
  if [[ -n "${XDG_DATA_DIRS:-}" ]]; then
    local -a xdg_dirs=()
    local xdg_dir
    IFS=':' read -r -a xdg_dirs <<< "$XDG_DATA_DIRS"
    for xdg_dir in "${xdg_dirs[@]}"; do
      [[ -n "$xdg_dir" ]] || continue
      search_dirs+=("$xdg_dir/vulkan/icd.d")
    done
  fi
  search_dirs+=(
    "/usr/local/share/vulkan/icd.d"
    "/usr/share/vulkan/icd.d"
    "/etc/vulkan/icd.d"
  )

  local -a found=()
  local -A seen=()
  local -a matches=()
  local pat dir match real base
  for dir in "${search_dirs[@]}"; do
    [[ -d "$dir" ]] || continue
    for pat in "${patterns[@]}"; do
      [[ -n "$pat" ]] || continue
      mapfile -t matches < <(find "$dir" -maxdepth 1 \( -type f -o -type l \) -name "$pat" | sort)
      for match in "${matches[@]}"; do
        [[ -f "$match" ]] || continue
        base="$(basename "$match")"
        if [[ "$base" == lvp_icd* ]]; then
          continue
        fi
        real="$(realpath -e "$match")"
        if [[ -z "${seen[$real]+x}" ]]; then
          seen["$real"]=1
          found+=("$match")
        fi
      done
    done
  done

  if [[ "${#found[@]}" -eq 0 ]]; then
    return 2
  fi

  local IFS=':'
  printf '%s\n' "${found[*]}"
}

declare -A pci_id_to_vendor=()
declare -A vendor_to_pci_id=()
declare -A vendor_bins=()
declare -a sorted_vendor_names=()
declare -a vendor_labels=()

mapfile -t vendor_paths < <(find "$GPU_VENDORS_DIR" -maxdepth 1 \( -type f -o -type l \) -executable | sort)
for vendor_path in "${vendor_paths[@]}"; do
  vendor_name="$(basename "$vendor_path")"
  pci_id="$("$vendor_path" pci-vendor-id)"
  pci_id="${pci_id,,}"
  pci_id_to_vendor["$pci_id"]="$vendor_name"
  vendor_to_pci_id["$vendor_name"]="$pci_id"
  vendor_bins["$vendor_name"]="$vendor_path"
  sorted_vendor_names+=("$vendor_name")
  vendor_labels+=("${vendor_name} (${pci_id})")
done

if [[ "${#sorted_vendor_names[@]}" -eq 0 ]]; then
  printf 'error: no GPU vendor definitions found in %s\n' "$GPU_VENDORS_DIR" >&2
  exit 1
fi

selected_vendor=""
selected_pci_device=""
mesa_vk_device_select=""
dri_prime=""

if [[ -n "${UVR_GPU_VENDOR:-}" ]]; then
  requested="${UVR_GPU_VENDOR,,}"
  if [[ -z "${vendor_bins[$requested]+x}" ]]; then
    printf 'error: unsupported UVR_GPU_VENDOR=%q (supported: %s)\n' \
      "$UVR_GPU_VENDOR" "$(join_with ', ' "${sorted_vendor_names[@]}")" >&2
    exit 1
  fi
  selected_vendor="$requested"
else
  declare -a drm_cards=()
  if [[ -d /sys/class/drm ]]; then
    mapfile -t drm_cards < <(find /sys/class/drm -maxdepth 1 -name 'card[0-9]*' | sort -V)
  fi

  declare -a card_vendor_ids=()
  declare -a card_device_ids=()
  declare -a card_classes=()
  declare -a card_boot_vgas=()
  declare -a card_pci_slots=()

  for card in "${drm_cards[@]}"; do
    vendor_file="$card/device/vendor"
    device_file="$card/device/device"
    class_file="$card/device/class"
    boot_vga_file="$card/device/boot_vga"
    [[ -r "$vendor_file" && -r "$device_file" ]] || continue

    card_class=""
    if [[ -r "$class_file" ]]; then
      card_class="$(tr '[:upper:]' '[:lower:]' < "$class_file" | tr -d '[:space:]')"
      [[ "$card_class" == 0x03* ]] || continue
    fi

    card_vendor_id="$(tr '[:upper:]' '[:lower:]' < "$vendor_file" | tr -d '[:space:]')"
    card_device_id="$(tr '[:upper:]' '[:lower:]' < "$device_file" | tr -d '[:space:]')"

    boot_vga=""
    if [[ -r "$boot_vga_file" ]]; then
      boot_vga="$(tr -d '[:space:]' < "$boot_vga_file")"
    fi

    pci_slot=""
    if [[ -e "$card/device" ]]; then
      pci_slot="$(basename "$(readlink -f "$card/device")")"
    fi

    card_vendor_ids+=("$card_vendor_id")
    card_device_ids+=("$card_device_id")
    card_classes+=("$card_class")
    card_boot_vgas+=("$boot_vga")
    card_pci_slots+=("$pci_slot")
  done

  total_display_cards="${#card_vendor_ids[@]}"
  declare -A matched_vendors=()
  declare -A discrete_vendors=()
  declare -a unsupported_ids=()

  for ((i = 0; i < total_display_cards; i++)); do
    vid="${card_vendor_ids[$i]}"
    if [[ -n "${pci_id_to_vendor[$vid]+x}" ]]; then
      vname="${pci_id_to_vendor[$vid]}"
      matched_vendors["$vname"]=1
      if is_discrete_card "${card_classes[$i]}" "${card_boot_vgas[$i]}" "$total_display_cards"; then
        discrete_vendors["$vname"]=1
      fi
    else
      unsupported_ids+=("$vid")
    fi
  done

  if [[ "${#matched_vendors[@]}" -eq 0 ]]; then
    printf 'error: no supported GPU found under /sys/class/drm (supported: %s)' \
      "$(join_with ', ' "${vendor_labels[@]}")" >&2
    if [[ "${#unsupported_ids[@]}" -gt 0 ]]; then
      printf ' (found PCI vendor IDs: %s)' "$(join_with ', ' "${unsupported_ids[@]}")" >&2
    fi
    printf '. Set UVR_GPU_VENDOR=%s to override.\n' \
      "$(join_with '|' "${sorted_vendor_names[@]}")" >&2
    exit 1
  elif [[ "${#matched_vendors[@]}" -eq 1 ]]; then
    for v in "${!matched_vendors[@]}"; do
      selected_vendor="$v"
    done
  elif [[ "${#discrete_vendors[@]}" -eq 1 ]]; then
    for v in "${!discrete_vendors[@]}"; do
      selected_vendor="$v"
    done
  else
    mapfile -t detected_vendors < <(printf '%s\n' "${!matched_vendors[@]}" | sort)
    printf 'error: multiple supported GPU vendors detected (%s); set UVR_GPU_VENDOR to choose one.\n' \
      "$(join_with ', ' "${detected_vendors[@]}")" >&2
    exit 1
  fi

  selected_idx=-1
  for ((i = 0; i < total_display_cards; i++)); do
    vid="${card_vendor_ids[$i]}"
    [[ "${pci_id_to_vendor[$vid]:-}" == "$selected_vendor" ]] || continue
    if [[ "$selected_idx" -lt 0 ]]; then
      selected_idx="$i"
    fi
    if is_discrete_card "${card_classes[$i]}" "${card_boot_vgas[$i]}" "$total_display_cards"; then
      selected_idx="$i"
      break
    fi
  done

  if [[ "$selected_idx" -ge 0 ]]; then
    vid="${card_vendor_ids[$selected_idx]}"
    did="${card_device_ids[$selected_idx]}"
    selected_pci_device="${vid#0x}:${did#0x}"

    if [[ "$total_display_cards" -gt 1 ]]; then
      mesa_vk_device_select="${MESA_VK_DEVICE_SELECT:-${selected_pci_device}!}"
      slot="${card_pci_slots[$selected_idx]}"
      if [[ -n "$slot" ]]; then
        dri_prime="${DRI_PRIME:-pci-${slot//[:.]/_}}"
      else
        dri_prime="${DRI_PRIME:-$selected_pci_device}"
      fi
    fi
  fi
fi

vendor_bin="${vendor_bins[$selected_vendor]}"

icds=""
rc=0
icds="$(find_hardware_vulkan_icds "$vendor_bin" icd-patterns)" || rc=$?
if [[ "$rc" -eq 2 ]]; then
  rc=0
  icds="$(find_hardware_vulkan_icds "$vendor_bin" icd-fallback-patterns)" || rc=$?
fi
if [[ "$rc" -ne 0 && "$rc" -ne 2 ]]; then
  exit "$rc"
fi
if [[ -z "$icds" ]]; then
  printf 'error: no hardware Vulkan ICD found for GPU vendor %q in Vulkan ICD directories.\n' \
    "$selected_vendor" >&2
  exit 1
fi

larp_variant="${UVR_LARP_VARIANT:-$("$vendor_bin" default-larp-variant)}"
larp_variant="${larp_variant,,}"
if [[ -z "$larp_variant" || "$larp_variant" == */* || "$larp_variant" == "." || "$larp_variant" == ".." || ! -d "$LARP_RELEASES_DIR/$larp_variant" ]]; then
  mapfile -t available_variants < <(find "$LARP_RELEASES_DIR" -mindepth 1 -maxdepth 1 -printf '%f\n' | sort)
  printf 'error: unsupported UVR_LARP_VARIANT=%q (available: %s)\n' \
    "$larp_variant" "$(join_with ', ' "${available_variants[@]}")" >&2
  exit 1
fi
larp_dir="$(realpath -e "$LARP_RELEASES_DIR/$larp_variant")"

vendor_env_json="$("$vendor_bin" configure-env)"
if ! jq -e 'type == "object"' >/dev/null <<< "$vendor_env_json"; then
  printf 'error: vendor script %s returned invalid env JSON\n' "$vendor_bin" >&2
  exit 1
fi

jq -n \
  --arg vendor "$selected_vendor" \
  --arg pciVendorId "${vendor_to_pci_id[$selected_vendor]}" \
  --arg pciDevice "$selected_pci_device" \
  --arg vulkanIcds "$icds" \
  --arg larpVariant "$larp_variant" \
  --arg larpDir "$larp_dir" \
  --argjson vendorEnv "$vendor_env_json" \
  --arg mesaSelect "$mesa_vk_device_select" \
  --arg driPrime "$dri_prime" \
  '{
    vendor: $vendor,
    pciVendorId: $pciVendorId,
    pciDevice: $pciDevice,
    vulkanIcds: $vulkanIcds,
    larpVariant: $larpVariant,
    larpDir: $larpDir,
    env: (
      $vendorEnv
      + (if $mesaSelect != "" then { MESA_VK_DEVICE_SELECT: $mesaSelect } else {} end)
      + (if $driPrime != "" then { DRI_PRIME: $driPrime } else {} end)
    )
  }'
