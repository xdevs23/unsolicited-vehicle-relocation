// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

#[must_use]
pub fn feature_enabled_for_disable_env(value: Option<&str>) -> bool {
    !value.is_some_and(|raw| {
        let trimmed = raw.trim();
        trimmed == "1"
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed.eq_ignore_ascii_case("on")
    })
}
