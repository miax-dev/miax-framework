//! Bounded incident bundles written after an unclean shutdown.

use crate::logging::{RUNTIME_LOG, SUPERVISOR_LOG, rotated_path};
use crate::state::{RECOVERY_FILE, STATUS_FILE, SessionRecord, StateStore};
use crate::time;
use miax_supervisor_protocol::PROTOCOL_VERSION;
use serde_json::{Value, json};
use std::fs::{self, DirBuilder, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub const INCIDENTS_DIRECTORY: &str = "incidents";
/// Upper bound for each log tail copied into a bundle.
const LOG_TAIL_BYTES: u64 = 256 * 1024;

pub struct IncidentContext<'a> {
    pub logs_directory: &'a Path,
    pub state: &'a StateStore,
    pub keep: usize,
    pub previous_session: Option<&'a SessionRecord>,
    pub runtime_executable: &'a str,
}

/// Write a bundle under `logs/incidents/<timestamp>/` and prune old bundles.
pub fn write_bundle(context: &IncidentContext<'_>) -> io::Result<PathBuf> {
    let now = SystemTime::now();
    let incidents = context.logs_directory.join(INCIDENTS_DIRECTORY);
    DirBuilder::new()
        .recursive(true)
        .mode(0o750)
        .create(&incidents)?;

    let mut bundle = incidents.join(time::compact(now));
    let mut suffix = 1;
    while bundle.exists() {
        bundle = incidents.join(format!("{}-{suffix}", time::compact(now)));
        suffix += 1;
    }
    DirBuilder::new().mode(0o750).create(&bundle)?;

    for name in [SUPERVISOR_LOG, RUNTIME_LOG] {
        let tail = log_tail(&context.logs_directory.join(name), LOG_TAIL_BYTES);
        fs::write(bundle.join(format!("{name}.tail")), tail)?;
    }

    let read_json = |name: &str| -> Value {
        fs::read(context.state.path(name))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or(Value::Null)
    };
    let runtime_target = fs::canonicalize(context.runtime_executable)
        .map(|path| path.display().to_string())
        .ok();
    let incident = json!({
        "created_at": time::rfc3339(now),
        "reason": "unclean_shutdown",
        "previous_session": context.previous_session,
        "versions": {
            "supervisor": env!("CARGO_PKG_VERSION"),
            "protocol": PROTOCOL_VERSION,
            "runtime_executable": context.runtime_executable,
            "runtime_executable_resolved": runtime_target,
        },
        "state": {
            "disabled": context.state.is_disabled(),
            "recovery": read_json(RECOVERY_FILE),
            "last_status": read_json(STATUS_FILE),
        },
    });
    let mut bytes = serde_json::to_vec_pretty(&incident).map_err(io::Error::other)?;
    bytes.push(b'\n');
    fs::write(bundle.join("incident.json"), bytes)?;

    prune(&incidents, context.keep)?;
    Ok(bundle)
}

/// The last `limit` bytes of a log, reaching into the most recent rotated file
/// when the active file is shorter than the limit.
fn log_tail(path: &Path, limit: u64) -> Vec<u8> {
    let current = read_tail(path, limit);
    let remaining = limit.saturating_sub(current.len() as u64);
    if remaining == 0 {
        return current;
    }
    let mut combined = read_tail(&rotated_path(path, 1), remaining);
    combined.extend_from_slice(&current);
    combined
}

fn read_tail(path: &Path, limit: u64) -> Vec<u8> {
    let Ok(mut file) = File::open(path) else {
        return Vec::new();
    };
    let Ok(length) = file.metadata().map(|metadata| metadata.len()) else {
        return Vec::new();
    };
    let start = length.saturating_sub(limit);
    if file.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut bytes = Vec::new();
    let _ = file.take(limit).read_to_end(&mut bytes);
    bytes
}

fn prune(incidents: &Path, keep: usize) -> io::Result<()> {
    let mut bundles: Vec<PathBuf> = fs::read_dir(incidents)?
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| entry.path())
        .collect();
    bundles.sort();
    let excess = bundles.len().saturating_sub(keep);
    for bundle in bundles.into_iter().take(excess) {
        fs::remove_dir_all(bundle)?;
    }
    Ok(())
}
