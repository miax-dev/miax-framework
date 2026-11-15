//! Health check of a newly started supervisor: the control socket accepts the
//! `hello` handshake and answers `status` reporting the expected version.

use miax_supervisor_client::{ClientOptions, SupervisorClient};
use std::path::Path;
use std::time::Duration;

pub async fn probe(socket: &Path, expected_version: &str, timeout: Duration) -> Result<(), String> {
    let options = ClientOptions {
        connect_timeout: timeout,
        request_timeout: timeout,
        reconnect_attempts: 0,
        ..ClientOptions::default()
    };
    let mut client = SupervisorClient::connect_with(socket, options)
        .await
        .map_err(|error| format!("control socket: {error}"))?;
    let status = client
        .status()
        .await
        .map_err(|error| format!("status: {error}"))?;
    let reported = status
        .view()
        .supervisor
        .and_then(|supervisor| supervisor.version)
        .ok_or_else(|| "status did not report a supervisor version".to_owned())?;
    if (expected_version.contains("+local.") && reported != expected_version)
        || without_build_metadata(&reported) != without_build_metadata(expected_version)
    {
        return Err(format!(
            "control socket answered with supervisor {reported}, expected {expected_version}"
        ));
    }
    Ok(())
}

fn without_build_metadata(version: &str) -> &str {
    let version = version.strip_prefix('v').unwrap_or(version);
    version.split('+').next().unwrap_or(version)
}
