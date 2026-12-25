use std::env;

fn valid_version(value: &str) -> bool {
    let mut parts = value.split('.');
    (0..3).all(|_| {
        parts.next().is_some_and(|part| {
            !part.is_empty()
                && (part.len() == 1 || !part.starts_with('0'))
                && part.bytes().all(|byte| byte.is_ascii_digit())
        })
    }) && parts.next().is_none()
}

fn main() {
    println!("cargo:rerun-if-env-changed=ROSCOE_SUPERVISOR_VERSION");
    if let Ok(version) = env::var("ROSCOE_SUPERVISOR_VERSION") {
        if !valid_version(&version) {
            panic!("ROSCOE_SUPERVISOR_VERSION must be a numeric x.y.z version");
        }
        println!("cargo:rustc-env=ROSCOE_SUPERVISOR_VERSION={version}");
    }
}
