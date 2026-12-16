# SPDX-License-Identifier: MIT
action="${1:?missing GPU vendor action}"

case "$action" in
  pci-vendor-id)
    printf '0x1002\n'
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
      '{
        AMD_VULKAN_ICD: $amd_vulkan_icd
      }'
    ;;
  *)
    printf 'error: unknown amd vendor action: %s\n' "$action" >&2
    exit 1
    ;;
esac
