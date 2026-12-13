# SPDX-License-Identifier: MIT
action="${1:?missing GPU vendor action}"

case "$action" in
  pci-vendor-id)
    printf '0x1002\n'
    ;;
  default-larp-variant)
    printf 'linux\n'
    ;;
  icd-patterns)
    printf '%s\n' \
      'radeon_icd.*.json' \
      'radeon_icd.json'
    ;;
  icd-fallback-patterns)
    printf '%s\n' \
      'amd_icd*.json'
    ;;
  configure-env)
    jq -n \
      --arg amd_vulkan_icd "${AMD_VULKAN_ICD:-RADV}" \
      --arg glass_prepass "${LARP_AMD_GLASS_PREPASS:-1}" \
      --arg fsr4_upgrade "${PROTON_FSR4_UPGRADE-1}" \
      --arg upscaler "${LARP_UPSCALER:-fsr}" \
      --arg upscaler_scale "${LARP_UPSCALER_SCALE:-balanced}" \
      '{
        AMD_VULKAN_ICD: $amd_vulkan_icd,
        LARP_AMD_GLASS_PREPASS: $glass_prepass,
        LARP_UPSCALER: $upscaler,
        LARP_UPSCALER_SCALE: $upscaler_scale,
        UVR_NEEDS_WIN11_LARP: "1"
      } + (if $fsr4_upgrade != "" then { PROTON_FSR4_UPGRADE: $fsr4_upgrade } else {} end)'
    ;;
  *)
    printf 'error: unknown amd vendor action: %s\n' "$action" >&2
    exit 1
    ;;
esac
