/// Artifact target key of the running platform, e.g. `macos-arm64`.
///
/// Catalog artifacts are keyed by `<os>-<arch>` where `os` is `macos`, `linux`
/// or `windows` and `arch` is `arm64` or `x86_64`.
pub fn current_target() -> String {
    let os = std::env::consts::OS;
    let arch = match std::env::consts::ARCH {
        "aarch64" => "arm64",
        "x86_64" => "x86_64",
        other => other,
    };
    format!("{os}-{arch}")
}
