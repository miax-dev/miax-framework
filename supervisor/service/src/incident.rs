//! Bounded incident bundles written after an unclean shutdown.

use crate::logging::{RUNTIME_LOG, SUPERVISOR_LOG, rotated_path};
use crate::package_operations::Receipt;
use crate::state::{RECOVERY_FILE, STATUS_FILE, SessionRecord, StateStore};
use crate::time;
use miax_supervisor_packages::JournalRecord;
use miax_supervisor_protocol::OperationResult;
use miax_supervisor_protocol::PROTOCOL_VERSION;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::{self, DirBuilder, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub const INCIDENTS_DIRECTORY: &str = "incidents";
/// Upper bound for each log tail copied into a bundle.
const LOG_TAIL_BYTES: u64 = 256 * 1024;
const HISTORY_LIMIT: usize = 32;
const RECEIPT_LIMIT_BYTES: u64 = 4 * 1024 * 1024;
const JOURNAL_TAIL_BYTES: u64 = 256 * 1024;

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
        "operations": {
            "receipts": receipt_history(&context.state.path("package-operations.json")),
            "journal": journal_history(&context.state.path("packages/journal.jsonl")),
        },
    });
    let mut bytes = serde_json::to_vec_pretty(&incident).map_err(io::Error::other)?;
    bytes.push(b'\n');
    fs::write(bundle.join("incident.json"), bytes)?;

    prune(&incidents, context.keep)?;
    Ok(bundle)
}

// Keep only control metadata. In particular, never copy free-form operation
// messages, artifact URLs, filesystem paths, environment or runtime output.
fn receipt_history(path: &Path) -> Value {
    let bytes = match bounded_read(path, RECEIPT_LIMIT_BYTES) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return json!({"status":"absent","entries":[]}),
        Err(error) => return history_error(error),
    };
    let receipts: HashMap<uuid::Uuid, Receipt> = match serde_json::from_slice(&bytes) {
        Ok(receipts) => receipts,
        Err(_) => return history_error("invalid receipt JSON"),
    };
    if receipts
        .iter()
        .any(|(id, receipt)| *id != receipt.snapshot.operation_id)
    {
        return history_error("receipt ID mismatch");
    }
    let total = receipts.len();
    let mut receipts: Vec<_> = receipts.into_values().collect();
    receipts.sort_by(|left, right| {
        right
            .updated_at
            .as_ref()
            .unwrap_or(&right.started_at)
            .cmp(left.updated_at.as_ref().unwrap_or(&left.started_at))
            .then_with(|| right.snapshot.operation_id.cmp(&left.snapshot.operation_id))
    });
    let entries: Vec<_> = receipts
        .into_iter()
        .take(HISTORY_LIMIT)
        .map(|receipt| {
            let operation = receipt.snapshot;
            let (error_code, packages, packages_total) = match &operation.result {
                Some(OperationResult::Failed { error }) => (Some(&error.code), Vec::new(), 0),
                Some(OperationResult::Succeeded { packages, .. }) => {
                    let summaries = packages.as_deref().unwrap_or_default();
                    let selected: Vec<_> = summaries.iter().take(HISTORY_LIMIT)
                        .map(|package| json!({
                            "id": clipped(&package.id),
                            "installed_version": package.installed_version.as_deref().map(clipped),
                            "previous_version": package.previous_version.as_deref().map(clipped),
                        })).collect();
                    (None, selected, summaries.len())
                }
                None => (None, Vec::new(), 0),
            };
            json!({
                "operation_id": operation.operation_id,
                "started_at": clipped(&receipt.started_at),
                "updated_at": receipt.updated_at.as_deref().map(clipped),
                "command": receipt.command,
                "state": operation.state,
                "sequence": operation.sequence,
                "percentage": operation.percentage,
                "handover_target": receipt.supervisor_version.as_deref().map(clipped),
                "error_code": error_code,
                "packages": packages,
                "packages_total": packages_total,
                "packages_truncated": packages_total > HISTORY_LIMIT,
            })
        })
        .collect();
    json!({"status":"available","total":total,"truncated":total > entries.len(),"entries":entries})
}

fn journal_history(path: &Path) -> Value {
    let mut file = match open_history(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return json!({"status":"absent","entries":[]});
        }
        Err(error) => return history_error(error),
    };
    let length = match file.metadata() {
        Ok(metadata) => metadata.len(),
        Err(error) => return history_error(error),
    };
    let start = length.saturating_sub(JOURNAL_TAIL_BYTES);
    if let Err(error) = file.seek(SeekFrom::Start(start)) {
        return history_error(error);
    }
    let mut bytes = Vec::new();
    if let Err(error) = file.take(length - start).read_to_end(&mut bytes) {
        return history_error(error);
    }
    let begin = if start == 0 {
        0
    } else {
        bytes
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(bytes.len(), |index| index + 1)
    };
    let mut malformed = 0;
    let mut entries = Vec::new();
    let mut records = 0;
    for line in bytes[begin..]
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .rev()
    {
        let record: JournalRecord = match serde_json::from_slice(line) {
            Ok(record) => record,
            Err(_) => {
                malformed += 1;
                continue;
            }
        };
        records += 1;
        if entries.len() < HISTORY_LIMIT {
            entries.push(json!({
                "operation_id":record.operation_id,
                "at":record.at.to_string(),
                "kind":record.kind,
                "phase":record.phase,
                "package":clipped(&record.package),
                "from_version":record.from_version,
                "to_version":record.to_version,
            }));
        }
    }
    json!({"status":if malformed == 0 { "available" } else { "partial" },
        "truncated":start > 0 || records > entries.len(),
        "malformed_records":malformed,"entries":entries})
}

fn open_history(path: &Path) -> io::Result<File> {
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "history is not a regular file",
        ));
    }
    Ok(file)
}

fn bounded_read(path: &Path, limit: u64) -> io::Result<Option<Vec<u8>>> {
    let file = match open_history(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "history exceeds incident capture limit",
        ));
    }
    Ok(Some(bytes))
}

fn clipped(value: &str) -> String {
    value.chars().take(128).collect()
}

fn history_error(error: impl std::fmt::Display) -> Value {
    json!({"status":"unavailable","error":error.to_string(),"entries":[]})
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

#[cfg(test)]
mod tests {
    use super::*;
    use miax_supervisor_protocol::{
        ControlCommand, ControlError, ControlErrorCode, OperationSnapshot, OperationState,
    };
    use uuid::Uuid;

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("miax-incident-{}", Uuid::new_v4()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn captures_bounded_operation_metadata_without_free_form_payloads() {
        let fixture = Fixture::new();
        let state = StateStore::open(&fixture.0.join("state")).unwrap();
        let mut receipts = HashMap::new();
        for index in 0..40 {
            let id = Uuid::new_v4();
            receipts.insert(
                id,
                Receipt {
                    snapshot: OperationSnapshot {
                        operation_id: id,
                        state: OperationState::Failed,
                        sequence: 2,
                        percentage: None,
                        message: Some("private-operation-detail".to_owned()),
                        result: Some(OperationResult::Failed {
                            error: ControlError {
                                code: ControlErrorCode::PackageOperationFailed,
                                message: "private-download-url-and-token".to_owned(),
                            },
                        }),
                    },
                    started_at: format!("2026-11-09T18:00:{index:02}Z"),
                    updated_at: None,
                    command: Some(ControlCommand::Install),
                    supervisor_version: None,
                },
            );
        }
        fs::write(
            state.path("package-operations.json"),
            serde_json::to_vec(&receipts).unwrap(),
        )
        .unwrap();
        let bundle = write_bundle(&IncidentContext {
            logs_directory: &fixture.0.join("logs"),
            state: &state,
            keep: 3,
            previous_session: None,
            runtime_executable: "/example/runtime",
        })
        .unwrap();
        let text = fs::read_to_string(bundle.join("incident.json")).unwrap();
        let incident: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            incident["operations"]["receipts"]["entries"]
                .as_array()
                .unwrap()
                .len(),
            HISTORY_LIMIT
        );
        assert_eq!(incident["operations"]["receipts"]["total"], 40);
        assert_eq!(incident["operations"]["receipts"]["truncated"], true);
        assert_eq!(
            incident["operations"]["receipts"]["entries"][0]["started_at"],
            "2026-11-09T18:00:39Z"
        );
        assert_eq!(
            incident["operations"]["receipts"]["entries"][0]["command"],
            "install"
        );
        assert_eq!(
            incident["operations"]["receipts"]["entries"][0]["error_code"],
            "package_operation_failed"
        );
        assert!(!text.contains("private-"));
    }

    #[test]
    fn reports_unreadable_history_and_retains_safe_journal_records() {
        let fixture = Fixture::new();
        let receipts = fixture.0.join("receipts.json");
        fs::write(&receipts, b"not-json").unwrap();
        assert_eq!(receipt_history(&receipts)["status"], "unavailable");
        let journal = fixture.0.join("journal.jsonl");
        let record = json!({
            "operation_id": Uuid::new_v4(), "at": "2026-11-09T18:00:00Z",
            "kind": "install", "package": "example-resource", "phase": "activated",
            "from_version": "1.0.0", "to_version": "2.0.0",
            "staging_dir": "/private/staging", "message": "private-token",
        });
        fs::write(&journal, format!("{record}\n{{torn")).unwrap();
        let history = journal_history(&journal);
        assert_eq!(history["status"], "partial");
        assert_eq!(history["malformed_records"], 1);
        assert_eq!(history["entries"][0]["phase"], "activated");
        assert!(!history.to_string().contains("private"));
        let large = File::create(&receipts).unwrap();
        large.set_len(RECEIPT_LIMIT_BYTES + 1).unwrap();
        assert_eq!(receipt_history(&receipts)["status"], "unavailable");
        assert_eq!(
            receipt_history(&fixture.0.join("missing"))["status"],
            "absent"
        );
    }
}
