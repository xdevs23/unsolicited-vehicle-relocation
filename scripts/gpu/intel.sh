# SPDX-License-Identifier: MIT
action="${1:?missing GPU vendor action}"

case "$action" in
  pci-vendor-id)
    printf '0x8086\n'
    ;;
  default-larp-variant)
    printf 'arc\n'
    ;;
  icd-patterns)
    printf '%s\n' \
      'intel_icd.*.json' \
      'intel_icd.json'
    ;;
  icd-fallback-patterns)
    printf '%s\n' \
      'intel_hasvk_icd.*.json' \
      'intel_hasvk_icd.json'
    ;;
  configure-env)
    jq -n \
      --arg d3d12_dred "${LARP_D3D12_DRED-1}" \
      '{
        UVR_NEEDS_WIN11_LARP: "0"
      } + (if $d3d12_dred != "" then { LARP_D3D12_DRED: $d3d12_dred } else {} end)'
    ;;
  *)
    printf 'error: unknown intel vendor action: %s\n' "$action" >&2
    exit 1
    ;;
esac
