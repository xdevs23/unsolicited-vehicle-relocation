// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

fn main() -> Result<(), uvr_registry_gen::RegistryGenError> {
    uvr_registry_gen::generate_layer_registry()
}
