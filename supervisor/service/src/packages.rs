//! Package commands of the control protocol on top of
//! [`miax_supervisor_packages::PackageManager`]: listing, update checks and
//! long-running install, update, remove and rollback operations.
//!
//! Package operations run on a private Tokio runtime and never touch the
//! running runtime process unless the package being activated is the
//! configured `runtime_package`; that runtime is suspended around activation
//! and must become ready again, or the activation is rolled back. Activating a
//! package of kind `supervisor` hands over to `miax-launcher` once the
//! operation has reported success.

use crate::handover::{Handover, SwitchRequest};
use crate::logging::Logger;
use crate::package_operations::OperationStore;
use crate::runtime::{ManagedRuntime, SUPERVISOR_VERSION, installed_supervisor_version};
use crate::state::StateStore;
use miax_supervisor_packages::{
    ActivationGuard, Catalog, ComponentState, DetectionDepth, InstallManifest, InstalledPackage,
    LocalImportSourceConfig, ManifestEntry, PackageError, PackageKind, PackageManager,
    PackageManagerOptions, PackagesConfig, Plan, PlanAction, PlanStep, ProgressEvent,
    ResolveRequest, Selection, VerifiedCatalog, current_target,
};
use miax_supervisor_protocol::{
    CatalogSummary, CheckUpdatesParams, CommandParams, ControlCommand, ControlError,
    ControlErrorCode, ControlResponse, InstallLocalImportParams, InstallParams, OperationResult,
    OperationSnapshot, OperationState, PackageIdParams, PackageState, PackageSummary,
    PackageUpdate, PackagesStatus, ProgressPercentage, UpdateParams,
};
use semver::{Version, VersionReq};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use uuid::Uuid;

const DEFAULT_CHANNEL: &str = "stable";
const DEFAULT_SUPERVISOR_ENTRY: &str = "miax-supervisor";
/// Time for the pushed `operation_finished` frame to reach clients before a
/// supervisor hand-over closes the control socket.
const HANDOVER_GRACE: Duration = Duration::from_millis(1500);
const FIRST_PERIODIC_CHECK: Duration = Duration::from_secs(60);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

pub struct PackageService {
    handle: tokio::runtime::Handle,
    tokio: Mutex<Option<tokio::runtime::Runtime>>,
    inner: Arc<Inner>,
}

struct Inner {
    manager: PackageManager,
    channel: String,
    local_import_sources: BTreeMap<String, LocalImportSourceConfig>,
    runtime_package: Option<String>,
    runtime: OnceLock<Arc<dyn ManagedRuntime>>,
    handover: Arc<Handover>,
    log: Logger,
    operations: Mutex<HashMap<Uuid, OperationSnapshot>>,
    receipts: Mutex<OperationStore>,
    cancellation: Mutex<Option<(Uuid, Arc<AtomicBool>)>>,
    recovery_error: Mutex<Option<ControlError>>,
    busy: Mutex<Option<Uuid>>,
    summary: Mutex<PackagesStatus>,
}

impl PackageService {
    /// Build the package manager from the `[packages]` section. Package state
    /// lives in `<state directory>/packages`.
    pub fn new(
        config: &PackagesConfig,
        state: &StateStore,
        handover: Arc<Handover>,
        log: Logger,
    ) -> Result<Self, String> {
        let trusted_keys = config
            .trusted_keys()
            .map_err(|error| format!("packages.trusted_keys: {error}"))?;
        config
            .validate_local_import_sources()
            .map_err(|error| format!("packages.local_import_sources: {error}"))?;
        let supervisor_version = Version::parse(installed_supervisor_version())
            .map_err(|error| format!("invalid supervisor version: {error}"))?;
        let channel = config
            .channel
            .clone()
            .unwrap_or_else(|| DEFAULT_CHANNEL.to_owned());
        let receipts = OperationStore::load(state.path("package-operations.json"))
            .map_err(|error| format!("cannot read package operation receipts: {error}"))?;
        let operations = receipts
            .receipts
            .iter()
            .map(|(id, receipt)| {
                let mut snapshot = receipt.snapshot.clone();
                if matches!(
                    snapshot.state,
                    OperationState::Accepted | OperationState::Running
                ) {
                    snapshot.result = None;
                }
                (*id, snapshot)
            })
            .collect();
        let manager = PackageManager::new(PackageManagerOptions {
            components_directory: config.components_directory.clone(),
            state_directory: state.path("packages"),
            catalog_url: config.catalog_url.clone(),
            local_bundle_directory: config.local_bundle_directory.clone(),
            channel: channel.clone(),
            trusted_keys,
            supervisor_version,
            target: current_target().to_owned(),
            limits: config.limits(),
            user_agent: format!("miax-supervisor/{SUPERVISOR_VERSION}"),
        })
        .map_err(|error| format!("packages: {error}"))?;
        let tokio = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("packages")
            .enable_all()
            .build()
            .map_err(|error| format!("cannot start the package runtime: {error}"))?;
        let service = Self {
            handle: tokio.handle().clone(),
            tokio: Mutex::new(Some(tokio)),
            inner: Arc::new(Inner {
                manager,
                channel,
                local_import_sources: config.local_import_sources.clone(),
                runtime_package: config.runtime_package.clone(),
                runtime: OnceLock::new(),
                handover,
                log,
                operations: Mutex::new(operations),
                receipts: Mutex::new(receipts),
                cancellation: Mutex::new(None),
                recovery_error: Mutex::new(None),
                busy: Mutex::new(None),
                summary: Mutex::new(PackagesStatus {
                    updates_available: None,
                    last_check_at: None,
                    last_error: None,
                    busy: None,
                }),
            }),
        };
        if let Some(hours) = config.check_interval_hours.filter(|hours| *hours > 0) {
            service.start_periodic_check(Duration::from_secs(hours.saturating_mul(3600)));
        }
        Ok(service)
    }

    /// Finish or undo package operations interrupted by a crash and align the
    /// supervisor package with the version the launcher actually started.
    /// Call before the runtime starts.
    pub fn recover(&self) {
        let inner = Arc::clone(&self.inner);
        self.handle.block_on(async move {
            match inner.manager.recover_interrupted().await {
                Ok(report) => {
                    for operation in report.operations {
                        inner.log.warn(&format!(
                            "recovered interrupted package operation {:?} on {}: {:?}",
                            operation.kind, operation.package, operation.outcome
                        ));
                    }
                }
                Err(error) => {
                    inner.block_recovery(format!("cannot recover package operations: {error}"));
                    return;
                }
            }
            inner.align_supervisor_package().await;
            if let Err(error) = inner.recover_receipts() {
                inner.block_recovery(format!(
                    "cannot recover package operation receipts: {error}"
                ));
            }
            inner.recount_updates();
        });
    }

    /// Give the service the runtime it suspends around runtime package
    /// changes.
    pub fn attach_runtime(&self, runtime: Arc<dyn ManagedRuntime>) {
        let _ = self.inner.runtime.set(runtime);
    }

    pub fn status(&self) -> PackagesStatus {
        let mut summary = self
            .inner
            .summary
            .lock()
            .map(|summary| summary.clone())
            .unwrap_or_else(|_| PackagesStatus {
                updates_available: None,
                last_check_at: None,
                last_error: None,
                busy: None,
            });
        summary.busy = self.inner.busy.lock().ok().and_then(|busy| *busy);
        if let Ok(recovery) = self.inner.recovery_error.lock()
            && let Some(error) = &*recovery
        {
            summary.last_error = Some(error.clone());
        }
        summary
    }

    /// Answer `list_packages` and `check_updates`.
    pub fn respond(
        &self,
        command: ControlCommand,
        params: &CommandParams,
    ) -> Result<ControlResponse, ControlError> {
        let inner = Arc::clone(&self.inner);
        match (command, params) {
            (ControlCommand::CancelOperation, CommandParams::CancelOperation(params)) => {
                let id = Uuid::parse_str(&params.id)
                    .map_err(|_| error(ControlErrorCode::InvalidRequest, "invalid operation ID"))?;
                let cancellation = self.inner.cancellation.lock().map_err(|_| internal())?;
                match cancellation.as_ref() {
                    Some((current, flag)) if *current == id => {
                        flag.store(true, Ordering::SeqCst);
                        Ok(ControlResponse::OperationCancelRequested { operation_id: id })
                    }
                    _ => Err(error(
                        ControlErrorCode::InvalidRequest,
                        "operation is finished or cannot be cancelled; activation and rollback are never interrupted",
                    )),
                }
            }
            (ControlCommand::ListPackages, _) => {
                self.handle.block_on(async move { inner.list().await })
            }
            (ControlCommand::CheckUpdates, CommandParams::CheckUpdates(params)) => {
                let params = params.clone();
                self.handle
                    .block_on(async move { inner.check_updates(&params).await })
            }
            (ControlCommand::CheckUpdates, _) => self
                .handle
                .block_on(async move { inner.check_updates(&CheckUpdatesParams::default()).await }),
            _ => Err(error(
                ControlErrorCode::UnsupportedCommand,
                format!("{} is not a package query", command.name()),
            )),
        }
    }

    /// Accept `install`, `update`, `remove` or `rollback`. One package
    /// operation runs at a time.
    pub fn start_operation(
        &self,
        command: ControlCommand,
        params: CommandParams,
    ) -> Result<Uuid, ControlError> {
        if let Some(error) = self
            .inner
            .recovery_error
            .lock()
            .map_err(|_| internal())?
            .clone()
        {
            return Err(error);
        }
        let job = match (command, params) {
            (ControlCommand::Install, CommandParams::Install(params)) => Job::Install(params),
            (ControlCommand::InstallLocalImport, CommandParams::InstallLocalImport(params)) => {
                Job::InstallLocalImport(params)
            }
            (ControlCommand::Update, CommandParams::Update(params)) => Job::Update(params),
            (ControlCommand::Update, CommandParams::None) => Job::Update(UpdateParams::default()),
            (ControlCommand::Remove, CommandParams::Remove(params)) => Job::Remove(params),
            (ControlCommand::Rollback, CommandParams::Rollback(params)) => Job::Rollback(params),
            (command, _) => {
                return Err(error(
                    ControlErrorCode::InvalidRequest,
                    format!("missing or invalid params for {}", command.name()),
                ));
            }
        };
        let operation_id = match &job {
            Job::InstallLocalImport(params) => params.operation_id.unwrap_or_else(Uuid::new_v4),
            _ => Uuid::new_v4(),
        };
        if operation_id.is_nil() {
            return Err(error(
                ControlErrorCode::InvalidRequest,
                "operation ID must not be nil",
            ));
        }
        let cancellable = matches!(
            &job,
            Job::Install(_) | Job::InstallLocalImport(_) | Job::Update(_)
        );
        {
            let mut busy = self.inner.busy.lock().map_err(|_| internal())?;
            if let Some(current) = *busy {
                return Err(error(
                    ControlErrorCode::PackageBusy,
                    format!("package operation {current} is still running"),
                ));
            }
            if self
                .inner
                .operations
                .lock()
                .map_err(|_| internal())?
                .contains_key(&operation_id)
            {
                return Err(error(
                    ControlErrorCode::InvalidRequest,
                    "operation ID is already in use; query the existing operation",
                ));
            }
            *busy = Some(operation_id);
        }
        let snapshot = OperationSnapshot {
            operation_id,
            state: OperationState::Accepted,
            sequence: 0,
            percentage: None,
            message: None,
            result: None,
        };
        if let Err(error) = self
            .inner
            .save_receipt(snapshot.clone(), None, Some(command))
        {
            *self.inner.busy.lock().map_err(|_| internal())? = None;
            return Err(error);
        }
        self.inner
            .operations
            .lock()
            .map_err(|_| internal())?
            .insert(operation_id, snapshot);
        if cancellable {
            *self.inner.cancellation.lock().map_err(|_| internal())? =
                Some((operation_id, Arc::new(AtomicBool::new(false))));
        }
        let inner = Arc::clone(&self.inner);
        self.handle.spawn(async move {
            inner.progress(operation_id, Some(0), Some("Preparing".to_owned()));
            let outcome = inner.run(operation_id, job).await;
            inner.complete(operation_id, outcome).await;
        });
        Ok(operation_id)
    }

    pub fn get_operation(&self, operation_id: Uuid) -> Option<OperationSnapshot> {
        self.inner
            .operations
            .lock()
            .ok()?
            .get(&operation_id)
            .cloned()
    }

    /// Stop background work. A package operation still running is abandoned
    /// at its next step and finished or undone by `recover` on the next start.
    pub fn shutdown(&self) {
        let tokio = self.tokio.lock().ok().and_then(|mut tokio| tokio.take());
        if let Some(tokio) = tokio {
            tokio.shutdown_timeout(SHUTDOWN_TIMEOUT);
        }
    }

    fn start_periodic_check(&self, interval: Duration) {
        let inner = Arc::clone(&self.inner);
        self.handle.spawn(async move {
            tokio::time::sleep(FIRST_PERIODIC_CHECK).await;
            loop {
                let idle = inner
                    .busy
                    .lock()
                    .map(|busy| busy.is_none())
                    .unwrap_or(false);
                if idle {
                    match inner.check_updates(&CheckUpdatesParams::default()).await {
                        Ok(_) => inner.log.info("periodic package update check finished"),
                        Err(failure) => inner.log.warn(&format!(
                            "periodic package update check failed: {}",
                            failure.message
                        )),
                    }
                }
                tokio::time::sleep(interval).await;
            }
        });
    }
}

enum Job {
    Install(InstallParams),
    InstallLocalImport(InstallLocalImportParams),
    Update(UpdateParams),
    Remove(PackageIdParams),
    Rollback(PackageIdParams),
}

/// Result of a package operation before it is published.
struct Outcome {
    packages: Vec<PackageSummary>,
    message: Option<String>,
    switch: Option<SwitchRequest>,
}

impl Inner {
    fn block_recovery(&self, message: String) {
        self.log.error(&message);
        let failure = error(
            ControlErrorCode::PackageOperationFailed,
            format!(
                "{message}. Package changes are blocked until recovery succeeds; inspect the service logs and restart after correcting the cause."
            ),
        );
        if let Ok(mut recovery) = self.recovery_error.lock() {
            *recovery = Some(failure.clone());
        }
        if let Ok(mut operations) = self.operations.lock() {
            for snapshot in operations.values_mut() {
                if matches!(
                    snapshot.state,
                    OperationState::Accepted | OperationState::Running
                ) {
                    snapshot.state = OperationState::Failed;
                    snapshot.sequence += 1;
                    snapshot.message = Some(failure.message.clone());
                    snapshot.result = Some(OperationResult::Failed {
                        error: failure.clone(),
                    });
                }
            }
        }
    }
    fn save_receipt(
        &self,
        snapshot: OperationSnapshot,
        target: Option<String>,
        command: Option<ControlCommand>,
    ) -> Result<(), ControlError> {
        self.receipts.lock().map_err(|_| internal())?.persist(snapshot, target, command)
            .map_err(|failure| error(ControlErrorCode::InternalError,
                format!("Cannot persist package operation result: {failure}. Inspect packages before retrying.")))
    }

    fn recover_receipts(&self) -> Result<(), String> {
        let mut receipts = self
            .receipts
            .lock()
            .map_err(|_| "package receipts lock poisoned")?;
        receipts
            .recover(installed_supervisor_version())
            .map_err(|error| error.to_string())?;
        let mut operations = self
            .operations
            .lock()
            .map_err(|_| "package operations lock poisoned")?;
        *operations = receipts
            .receipts
            .iter()
            .map(|(id, receipt)| (*id, receipt.snapshot.clone()))
            .collect();
        Ok(())
    }

    async fn list(&self) -> Result<ControlResponse, ControlError> {
        let statuses = self
            .manager
            .detect(DetectionDepth::Quick)
            .await
            .map_err(|failure| map_error(failure, false))?;
        let inventory = self
            .manager
            .inventory()
            .map_err(|failure| map_error(failure, false))?;
        let catalog = self.manager.cached_catalog().ok().flatten();
        let packages = statuses
            .into_iter()
            .map(|status| {
                let installed = inventory.get(&status.id);
                let entry = catalog
                    .as_deref()
                    .and_then(|verified| verified.catalog.package(&status.id));
                PackageSummary {
                    name: installed
                        .map(|installed| installed.name.clone())
                        .or_else(|| entry.map(|entry| entry.name.clone())),
                    kind: installed
                        .map(|installed| label(&installed.kind))
                        .or_else(|| entry.map(|entry| label(&entry.kind))),
                    selection: status.selection.as_ref().map(label),
                    state: match status.state {
                        ComponentState::Absent => PackageState::Absent,
                        ComponentState::Installed => PackageState::Installed,
                        ComponentState::Incompatible => PackageState::Incompatible,
                        ComponentState::Damaged => PackageState::Damaged,
                    },
                    installed_version: status.installed_version.map(|v| v.to_string()),
                    previous_version: installed
                        .and_then(|installed| installed.previous_version.as_ref())
                        .map(ToString::to_string),
                    installed_at: installed.map(|installed| rfc3339(installed.installed_at)),
                    reason: status.reason,
                    available_version: entry.and_then(|entry| {
                        entry
                            .versions_in_channel(&self.channel)
                            .next()
                            .map(|version| version.version.to_string())
                    }),
                    id: status.id,
                }
            })
            .collect();
        Ok(ControlResponse::Packages {
            packages,
            catalog: catalog.map(|verified| CatalogSummary {
                sequence: verified.catalog.sequence,
                channel: self.channel.clone(),
                expires_at: verified.catalog.expires_at.map(rfc3339),
            }),
        })
    }

    /// Fetch and verify the catalog and plan updates of installed packages.
    /// Records the result in the status summary for the configured channel.
    async fn check_updates(
        &self,
        params: &CheckUpdatesParams,
    ) -> Result<ControlResponse, ControlError> {
        let channel = params
            .channel
            .clone()
            .unwrap_or_else(|| self.channel.clone());
        let result = self.plan_updates(&channel).await;
        let checked_at = crate::time::now_rfc3339();
        if channel == self.channel
            && let Ok(mut summary) = self.summary.lock()
        {
            summary.last_check_at = Some(checked_at.clone());
            match &result {
                Ok(plan) => {
                    summary.updates_available = Some(count(plan.steps.len()));
                    summary.last_error = None;
                }
                Err(failure) => summary.last_error = Some(failure.clone()),
            }
        }
        let plan = result?;
        Ok(ControlResponse::Updates {
            channel: plan.channel.clone(),
            catalog_sequence: plan.catalog_sequence,
            checked_at,
            updates: plan.steps.iter().map(update_summary).collect(),
            download_bytes: plan.download_bytes,
        })
    }

    /// Updates of every installed package from a freshly fetched catalog,
    /// without supervisor versions the launcher recorded as failed.
    async fn plan_updates(&self, channel: &str) -> Result<Plan, ControlError> {
        let catalog = self.catalog().await?;
        let inventory = self
            .manager
            .inventory()
            .map_err(|failure| map_error(failure, false))?;
        let options = self.manager.options();
        let plan = miax_supervisor_packages::check_updates(
            &catalog.catalog,
            &inventory,
            channel,
            &options.supervisor_version,
            &options.target,
        )
        .map_err(|failure| map_error(failure, false))?;
        Ok(self.without_failed_supervisors(plan))
    }

    /// Recount available updates from the cached catalog after a change,
    /// without fetching.
    fn recount_updates(&self) {
        let Ok(Some(catalog)) = self.manager.cached_catalog() else {
            return;
        };
        if let Err(failure) = self.validate_configured_catalog(&catalog.catalog) {
            if let Ok(mut summary) = self.summary.lock() {
                summary.updates_available = None;
                summary.last_error = Some(failure);
            }
            return;
        }
        let Ok(inventory) = self.manager.inventory() else {
            return;
        };
        let options = self.manager.options();
        let Ok(plan) = miax_supervisor_packages::check_updates(
            &catalog.catalog,
            &inventory,
            &self.channel,
            &options.supervisor_version,
            &options.target,
        ) else {
            return;
        };
        let plan = self.without_failed_supervisors(plan);
        if let Ok(mut summary) = self.summary.lock() {
            summary.updates_available = Some(count(plan.steps.len()));
        }
    }

    fn without_failed_supervisors(&self, mut plan: Plan) -> Plan {
        let failed = self.handover.failed_versions();
        let before = plan.steps.len();
        plan.steps.retain(|step| {
            let skip =
                step.kind == PackageKind::Supervisor && failed.contains(&step.version.to_string());
            if skip {
                self.log.info(&format!(
                    "skipping supervisor {} {}: the launcher recorded it as failed",
                    step.id, step.version
                ));
            }
            !skip
        });
        if plan.steps.len() != before {
            plan.download_bytes = plan.steps.iter().map(|step| step.artifact.size).sum();
        }
        plan
    }

    async fn run(&self, operation_id: Uuid, job: Job) -> Result<Outcome, ControlError> {
        match job {
            Job::Install(params) => {
                let plan = self.plan_install(&params, None).await?;
                self.apply(operation_id, plan, true, None).await
            }
            Job::InstallLocalImport(params) => {
                let source = self
                    .local_import_sources
                    .get(&params.source)
                    .ok_or_else(|| {
                        error(
                            ControlErrorCode::InvalidRequest,
                            format!("unknown local import source {:?}", params.source),
                        )
                    })?;
                let expected_bundle = params.bundle_sha256;
                let request = InstallParams {
                    packages: params.packages,
                    channel: params.channel,
                };
                let plan = self
                    .plan_install(&request, Some((source, &expected_bundle)))
                    .await?;
                self.apply(
                    operation_id,
                    plan,
                    true,
                    Some((&source.directory, &expected_bundle)),
                )
                .await
            }
            Job::Update(params) => {
                let explicit = params.packages.is_some();
                let channel = params
                    .channel
                    .clone()
                    .unwrap_or_else(|| self.channel.clone());
                self.progress(
                    operation_id,
                    Some(2),
                    Some("Checking for updates".to_owned()),
                );
                let plan = match &params.packages {
                    None => self.plan_updates(&channel).await?,
                    Some(ids) => self.plan_explicit_update(ids, &channel).await?,
                };
                self.apply(operation_id, plan, explicit, None).await
            }
            Job::Remove(params) => self.remove(operation_id, &params.id).await,
            Job::Rollback(params) => self.rollback(operation_id, &params.id).await,
        }
    }

    async fn plan_install(
        &self,
        params: &InstallParams,
        source: Option<(&LocalImportSourceConfig, &str)>,
    ) -> Result<Plan, ControlError> {
        let mut requested = Vec::new();
        for spec in &params.packages {
            let requirement = spec
                .version
                .as_deref()
                .map(parse_requirement)
                .transpose()
                .map_err(|message| {
                    error(
                        ControlErrorCode::InvalidRequest,
                        format!("{}: {message}", spec.id),
                    )
                })?;
            requested.push((spec.id.clone(), requirement));
        }
        let channel = params
            .channel
            .clone()
            .unwrap_or_else(|| self.channel.clone());
        let catalog = match source {
            None => self.catalog().await?,
            Some((source, expected_bundle)) => {
                let imported = self
                    .manager
                    .local_import_catalog(&source.directory)
                    .map_err(|failure| map_error(failure, true))?;
                if imported.sha256 != expected_bundle {
                    return Err(error(
                        ControlErrorCode::CatalogInvalid,
                        "the selected local import changed; review it before installing",
                    ));
                }
                validate_import_catalog(source, &imported.catalog)?;
                if requested
                    .iter()
                    .any(|(id, _)| imported.catalog.package(id).is_none())
                {
                    return Err(error(
                        ControlErrorCode::PackageNotFound,
                        "the selected import source does not contain every requested package",
                    ));
                }
                if let Some(configured) = self
                    .manager
                    .cached_catalog()
                    .map_err(|failure| map_error(failure, true))?
                {
                    self.validate_configured_catalog(&configured.catalog)?;
                }
                imported
            }
        };
        let mut reinstall: BTreeSet<String> = self
            .manager
            .detect(DetectionDepth::Quick)
            .await
            .map_err(|failure| map_error(failure, false))?
            .into_iter()
            .filter(|status| status.state == ComponentState::Damaged)
            .map(|status| status.id)
            .filter(|id| {
                if source.is_some() {
                    catalog.catalog.package(id).is_some()
                } else {
                    requested.iter().any(|(requested, _)| requested == id)
                }
            })
            .collect();
        if source.is_some() {
            let inventory = self
                .manager
                .inventory()
                .map_err(|failure| map_error(failure, false))?;
            let target = &self.manager.options().target;
            for package in &catalog.catalog.packages {
                let Some(installed) = inventory.get(&package.id) else {
                    continue;
                };
                let version = &package.versions[0];
                let matches = version.artifacts.get(target).is_some_and(|artifact| {
                    installed.version == version.version
                        && installed.target == *target
                        && installed.kind == package.kind
                        && installed.selection == package.selection
                        && installed.entry == artifact.entry
                        && installed.dependencies == version.dependencies
                        && installed.min_supervisor_version == version.min_supervisor_version
                        && InstallManifest::load(&installed.path)
                            .is_ok_and(|manifest| manifest.artifact_sha256 == artifact.sha256)
                });
                if !matches {
                    reinstall.insert(package.id.clone());
                }
            }
        }
        self.resolve(
            &catalog.catalog,
            channel,
            requested,
            false,
            reinstall.into_iter().collect(),
        )
    }

    async fn plan_explicit_update(
        &self,
        ids: &[String],
        channel: &str,
    ) -> Result<Plan, ControlError> {
        let catalog = self.catalog().await?;
        let requested = ids.iter().map(|id| (id.clone(), None)).collect();
        self.resolve(
            &catalog.catalog,
            channel.to_owned(),
            requested,
            true,
            Vec::new(),
        )
    }

    fn resolve(
        &self,
        catalog: &Catalog,
        channel: String,
        requested: Vec<(String, Option<VersionReq>)>,
        upgrade: bool,
        reinstall: Vec<String>,
    ) -> Result<Plan, ControlError> {
        let options = self.manager.options();
        let inventory = self
            .manager
            .inventory()
            .map_err(|failure| map_error(failure, false))?;
        miax_supervisor_packages::resolve(
            catalog,
            &inventory,
            &ResolveRequest {
                channel,
                requested,
                include_essential: false,
                upgrade,
                reinstall,
                supervisor_version: options.supervisor_version.clone(),
                target: options.target.clone(),
            },
        )
        .map_err(|failure| map_error(failure, false))
    }

    async fn catalog(&self) -> Result<Arc<VerifiedCatalog>, ControlError> {
        let catalog = self
            .manager
            .fresh_catalog()
            .await
            .map_err(|failure| map_error(failure, true))?;
        self.validate_configured_catalog(&catalog.catalog)?;
        Ok(catalog)
    }

    fn validate_configured_catalog(&self, catalog: &Catalog) -> Result<(), ControlError> {
        for (name, source) in &self.local_import_sources {
            if catalog
                .packages
                .iter()
                .any(|package| package.id.starts_with(&source.package_prefix))
            {
                return Err(error(
                    ControlErrorCode::CatalogInvalid,
                    format!(
                        "the configured catalog uses the namespace reserved for local import {name:?}"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Execute a plan. `explicit` marks a user-chosen supervisor version that
    /// may be retried even if the launcher recorded it as failed.
    async fn apply(
        &self,
        operation_id: Uuid,
        plan: Plan,
        explicit: bool,
        import: Option<(&Path, &str)>,
    ) -> Result<Outcome, ControlError> {
        if plan.is_empty() {
            if let Some((directory, expected_sha256)) = import {
                let source = self
                    .manager
                    .local_import_catalog(directory)
                    .map_err(|failure| map_error(failure, true))?;
                if source.sha256 != expected_sha256 {
                    return Err(error(
                        ControlErrorCode::CatalogInvalid,
                        "the selected local import changed; review it before installing",
                    ));
                }
            }
            let switch = if import.is_some() {
                None
            } else {
                self.pending_supervisor_switch()?
            };
            return Ok(Outcome {
                packages: Vec::new(),
                message: Some(if switch.is_some() {
                    "Completing an installed supervisor update".to_owned()
                } else {
                    "Everything is up to date".to_owned()
                }),
                switch,
            });
        }
        let total = plan.steps.len();
        let tracker = Tracker {
            inner: self,
            operation_id,
            total,
            index: Mutex::new(0),
        };
        let guard = RuntimeGuard { inner: self };
        let cancellation = self
            .cancellation
            .lock()
            .map_err(|_| internal())?
            .as_ref()
            .filter(|(id, _)| *id == operation_id)
            .map(|(_, flag)| Arc::clone(flag));
        let cancelled = || {
            cancellation
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::SeqCst))
        };
        let progress = |event| tracker.event(event);
        let installed = match import {
            Some((directory, expected_sha256)) => {
                self.manager
                    .execute_cancellable_from_local_import_checked(
                        directory,
                        expected_sha256,
                        &plan,
                        &guard,
                        &progress,
                        &cancelled,
                    )
                    .await
            }
            None => {
                self.manager
                    .execute_cancellable(&plan, &guard, &progress, &cancelled)
                    .await
            }
        }
        .map_err(|failure| map_error(failure, false))?;
        let switch = plan
            .steps
            .iter()
            .filter(|step| step.kind == PackageKind::Supervisor)
            .filter_map(|step| installed.iter().find(|package| package.id == step.id))
            .next_back()
            .and_then(|package| self.switch_request(package, explicit));
        let switch = match (switch, import) {
            (Some(request), _) => Some(request),
            (None, Some(_)) => None,
            (None, None) => self.pending_supervisor_switch()?,
        };
        Ok(Outcome {
            packages: installed.iter().map(installed_summary).collect(),
            message: None,
            switch,
        })
    }

    fn pending_supervisor_switch(&self) -> Result<Option<SwitchRequest>, ControlError> {
        let inventory = self
            .manager
            .inventory()
            .map_err(|failure| map_error(failure, false))?;
        let failed = self.handover.failed_versions();
        Ok(inventory
            .packages
            .values()
            .filter(|package| package.kind == PackageKind::Supervisor)
            .filter(|package| !failed.contains(&package.version.to_string()))
            .find_map(|package| self.switch_request(package, false)))
    }

    async fn remove(&self, operation_id: Uuid, id: &str) -> Result<Outcome, ControlError> {
        let inventory = self
            .manager
            .inventory()
            .map_err(|failure| map_error(failure, false))?;
        let installed = inventory.get(id).ok_or_else(|| {
            error(
                ControlErrorCode::PackageNotFound,
                format!("package {id} is not installed"),
            )
        })?;
        if self.runtime_package.as_deref() == Some(id) || installed.kind == PackageKind::Supervisor
        {
            return Err(error(
                ControlErrorCode::DependencyConflict,
                format!("package {id} is in use by the supervisor and cannot be removed"),
            ));
        }
        self.progress(operation_id, Some(50), Some(format!("Removing {id}")));
        self.manager
            .remove(id)
            .await
            .map_err(|failure| map_error(failure, false))?;
        Ok(Outcome {
            packages: Vec::new(),
            message: Some(format!("{id} removed")),
            switch: None,
        })
    }

    async fn rollback(&self, operation_id: Uuid, id: &str) -> Result<Outcome, ControlError> {
        self.manager
            .validate_rollback(id)
            .await
            .map_err(|failure| map_error(failure, false))?;
        self.progress(operation_id, Some(20), Some(format!("Rolling back {id}")));
        let is_runtime = self.runtime_package.as_deref() == Some(id);
        if is_runtime {
            self.suspend_runtime().await?;
        }
        let rolled_back = self.manager.rollback(id).await;
        let installed = match rolled_back {
            Ok(installed) => installed,
            Err(failure) => {
                if is_runtime {
                    self.resume_runtime(false).await;
                }
                return Err(map_error(failure, false));
            }
        };
        if is_runtime && let Err(failure) = self.trial_runtime().await {
            // The previous version does not start either; return to the
            // version that was running before.
            let restored = self.manager.recover_previous(id).await;
            self.resume_runtime(false).await;
            return Err(match restored {
                Ok(_) => error(
                    ControlErrorCode::PackageOperationFailed,
                    format!("{}; the rollback was undone", failure.message),
                ),
                Err(undo) => map_error(undo, false),
            });
        }
        let switch = (installed.kind == PackageKind::Supervisor)
            .then(|| self.switch_request(&installed, true))
            .flatten();
        Ok(Outcome {
            packages: vec![installed_summary(&installed)],
            message: Some(format!("{id} rolled back to {}", installed.version)),
            switch,
        })
    }

    /// Hand-over request for an activated supervisor package, or `None` when
    /// it is the running version.
    fn switch_request(&self, package: &InstalledPackage, explicit: bool) -> Option<SwitchRequest> {
        if Version::parse(installed_supervisor_version())
            .is_ok_and(|running| crate::runtime::same_supervisor_build(&running, &package.version))
        {
            return None;
        }
        let entry = package
            .entry
            .as_deref()
            .map(normalize_entry)
            .unwrap_or(DEFAULT_SUPERVISOR_ENTRY);
        let version = package.version.to_string();
        let mut request = SwitchRequest::new(&version, &package.path.join(entry));
        request.sha256 = InstallManifest::load(&package.path)
            .ok()
            .and_then(|manifest| {
                manifest.files.into_iter().find_map(|file| match file {
                    ManifestEntry::File { path, sha256, .. } if normalize_entry(&path) == entry => {
                        Some(sha256)
                    }
                    _ => None,
                })
            });
        request.retry_failed = explicit
            && self
                .handover
                .failed_versions()
                .iter()
                .any(|v| v == &version);
        Some(request)
    }

    /// Keep a hand-over operation running until the next supervisor confirms
    /// its own version. Clients reconnect using the durable operation ID.
    async fn complete(&self, operation_id: Uuid, outcome: Result<Outcome, ControlError>) {
        if let Ok(mut cancellation) = self.cancellation.lock() {
            *cancellation = None;
        }
        self.recount_updates();
        let runtime = self
            .runtime
            .get()
            .and_then(|runtime| runtime.status().ok())
            .map(|report| report.runtime);
        let mut switch = None;
        let mut snapshot = match self.operations.lock() {
            Ok(operations) => match operations.get(&operation_id) {
                Some(snapshot) => snapshot.clone(),
                None => return,
            },
            Err(_) => return,
        };
        snapshot.sequence += 1;
        match outcome {
            Ok(outcome) => {
                snapshot.message = outcome.message;
                if let Some(request) = outcome.switch {
                    if self.handover.launched_by_launcher() {
                        switch = Some(request);
                    } else {
                        snapshot.message = Some(format!(
                            "Supervisor {} is installed. Restart this custom service to activate it; no MIAX launcher is managing this process.",
                            request.version
                        ));
                    }
                }
                snapshot.state = if switch.is_some() {
                    OperationState::Running
                } else {
                    OperationState::Succeeded
                };
                snapshot.percentage =
                    ProgressPercentage::try_from(if switch.is_some() { 98 } else { 100 }).ok();
                if let Some(request) = &switch {
                    snapshot.message = Some(format!(
                        "Switching to supervisor {}; reconnecting automatically",
                        request.version
                    ));
                }
                snapshot.result = Some(OperationResult::Succeeded {
                    runtime,
                    packages: Some(outcome.packages),
                });
            }
            Err(failure) => {
                snapshot.state = OperationState::Failed;
                snapshot.message = Some(failure.message.clone());
                snapshot.result = Some(OperationResult::Failed { error: failure });
            }
        }
        let target = switch.as_ref().map(|request| request.version.clone());
        if let Err(failure) = self.save_receipt(snapshot.clone(), target, None) {
            self.log.error(&failure.message);
            snapshot.state = OperationState::Failed;
            snapshot.result = Some(OperationResult::Failed { error: failure });
            switch = None;
        }
        // A provisional result is retained in the receipt for the next process,
        // not exposed as finished while the hand-over is still running.
        if switch.is_some() {
            snapshot.result = None;
        }
        if let Ok(mut operations) = self.operations.lock() {
            operations.insert(operation_id, snapshot);
        }
        if let Some(request) = switch {
            tokio::time::sleep(HANDOVER_GRACE).await;
            match self.handover.request_supervisor_switch_with(&request) {
                Ok(()) => {
                    self.log.info(&format!(
                        "handing over to supervisor {} at {}",
                        request.version,
                        request.path.display()
                    ));
                    return;
                }
                Err(failure) => {
                    let mut snapshot = self
                        .operations
                        .lock()
                        .ok()
                        .and_then(|operations| operations.get(&operation_id).cloned());
                    if let Some(snapshot) = &mut snapshot {
                        snapshot.sequence += 1;
                        snapshot.state = OperationState::Failed;
                        let failure = error(
                            ControlErrorCode::PackageOperationFailed,
                            format!(
                                "Supervisor files are installed but switching versions failed: {failure}"
                            ),
                        );
                        snapshot.message = Some(failure.message.clone());
                        snapshot.result = Some(OperationResult::Failed { error: failure });
                        if let Err(failure) = self.save_receipt(snapshot.clone(), None, None) {
                            self.log.error(&failure.message);
                        }
                        if let Ok(mut operations) = self.operations.lock() {
                            operations.insert(operation_id, snapshot.clone());
                        }
                    }
                }
            }
        }
        if let Ok(mut busy) = self.busy.lock() {
            *busy = None;
        }
    }

    /// After a launcher rollback the package `current` link still names the
    /// rejected version; roll the package back so inventory and pruning match
    /// the running supervisor.
    async fn align_supervisor_package(&self) {
        if !self.handover.launched_by_launcher() {
            return;
        }
        let Ok(running) = Version::parse(installed_supervisor_version()) else {
            return;
        };
        let Ok(inventory) = self.manager.inventory() else {
            return;
        };
        let stale: Vec<String> = inventory
            .packages
            .values()
            .filter(|package| {
                package.kind == PackageKind::Supervisor
                    && !crate::runtime::same_supervisor_build(&package.version, &running)
                    && package.previous_version.as_ref().is_some_and(|previous| {
                        crate::runtime::same_supervisor_build(previous, &running)
                    })
            })
            .map(|package| package.id.clone())
            .collect();
        for id in stale {
            match self.manager.recover_previous(&id).await {
                Ok(_) => self.log.warn(&format!(
                    "package {id} rolled back to the running supervisor {running}"
                )),
                Err(failure) => self.log.error(&format!(
                    "cannot align package {id} with supervisor {running}: {failure}"
                )),
            }
        }
    }

    fn progress(&self, operation_id: Uuid, percentage: Option<u8>, message: Option<String>) {
        let Ok(mut operations) = self.operations.lock() else {
            return;
        };
        let Some(operation) = operations.get_mut(&operation_id) else {
            return;
        };
        let percentage = percentage.and_then(|value| ProgressPercentage::try_from(value).ok());
        let changed = operation.state != OperationState::Running
            || (percentage.is_some() && percentage != operation.percentage)
            || (message.is_some() && message != operation.message);
        if !changed {
            return;
        }
        operation.sequence += 1;
        operation.state = OperationState::Running;
        if percentage.is_some() {
            operation.percentage = percentage;
        }
        if message.is_some() {
            operation.message = message;
        }
    }

    fn runtime_manager(&self) -> Option<Arc<dyn ManagedRuntime>> {
        self.runtime.get().cloned()
    }

    async fn suspend_runtime(&self) -> Result<(), ControlError> {
        let Some(runtime) = self.runtime_manager() else {
            return Ok(());
        };
        tokio::task::spawn_blocking(move || runtime.suspend())
            .await
            .map_err(|_| internal())?
    }

    async fn trial_runtime(&self) -> Result<(), ControlError> {
        let Some(runtime) = self.runtime_manager() else {
            return Ok(());
        };
        tokio::task::spawn_blocking(move || runtime.resume(true))
            .await
            .map_err(|_| internal())?
    }

    async fn resume_runtime(&self, trial: bool) {
        let Some(runtime) = self.runtime_manager() else {
            return;
        };
        let result = tokio::task::spawn_blocking(move || runtime.resume(trial)).await;
        if let Ok(Err(failure)) = result {
            self.log.error(&format!(
                "the runtime did not start after the package change: {}",
                failure.message
            ));
        }
    }
}

/// Suspends the runtime around activation of the configured runtime package.
struct RuntimeGuard<'a> {
    inner: &'a Inner,
}

impl RuntimeGuard<'_> {
    fn applies(&self, step: &PlanStep) -> bool {
        self.inner.runtime_package.as_deref() == Some(step.id.as_str())
    }
}

impl ActivationGuard for RuntimeGuard<'_> {
    async fn before_activate(&self, step: &PlanStep) -> miax_supervisor_packages::Result<()> {
        if !self.applies(step) {
            return Ok(());
        }
        self.inner
            .suspend_runtime()
            .await
            .map_err(|failure| PackageError::ActivationRejected(failure.message))
    }

    async fn after_activate(&self, step: &PlanStep) -> miax_supervisor_packages::Result<()> {
        if !self.applies(step) {
            return Ok(());
        }
        self.inner
            .trial_runtime()
            .await
            .map_err(|failure| PackageError::ActivationRejected(failure.message))
    }

    async fn rolled_back(&self, step: &PlanStep) {
        if self.applies(step) {
            self.inner.resume_runtime(false).await;
        }
    }
}

/// Turns package progress events into operation percentages.
struct Tracker<'a> {
    inner: &'a Inner,
    operation_id: Uuid,
    total: usize,
    index: Mutex<usize>,
}

impl Tracker<'_> {
    fn event(&self, event: ProgressEvent) {
        let index = |update: Option<usize>| -> usize {
            let mut current = self.index.lock().map(|index| *index).unwrap_or(0);
            if let Some(update) = update
                && let Ok(mut index) = self.index.lock()
            {
                *index = update;
                current = update;
            }
            current
        };
        // Each step spans an equal share of 5..=95 percent.
        let percent = |step: usize, within: f64| -> u8 {
            let share = 90.0 / self.total.max(1) as f64;
            (5.0 + share * (step as f64 + within.clamp(0.0, 1.0))).round() as u8
        };
        let (percentage, message) = match event {
            ProgressEvent::PlanStarted { .. } => (Some(5), None),
            ProgressEvent::StepStarted {
                index: step,
                id,
                version,
                ..
            } => {
                index(Some(step));
                (
                    Some(percent(step, 0.0)),
                    Some(format!("Installing {id} {version}")),
                )
            }
            ProgressEvent::Downloading {
                id,
                received,
                total,
            } => {
                let fraction = if total == 0 {
                    0.0
                } else {
                    received as f64 / total as f64
                };
                (
                    Some(percent(index(None), fraction * 0.7)),
                    Some(format!("Downloading {id}")),
                )
            }
            ProgressEvent::Unpacking { id } => (
                Some(percent(index(None), 0.75)),
                Some(format!("Unpacking {id}")),
            ),
            ProgressEvent::Activating { id } => (
                Some(percent(index(None), 0.85)),
                Some(format!("Activating {id}")),
            ),
            ProgressEvent::Committed { id, version } => (
                Some(percent(index(None), 1.0)),
                Some(format!("{id} {version} installed")),
            ),
            ProgressEvent::RolledBack { id, reason } => {
                (None, Some(format!("{id} rolled back: {reason}")))
            }
            ProgressEvent::PlanFinished => (Some(95), None),
        };
        self.inner.progress(self.operation_id, percentage, message);
    }
}

fn parse_requirement(text: &str) -> Result<VersionReq, String> {
    let text = text.trim();
    if let Ok(version) = Version::parse(text) {
        return VersionReq::parse(&format!("={version}")).map_err(|error| error.to_string());
    }
    VersionReq::parse(text).map_err(|error| format!("invalid version requirement: {error}"))
}

fn normalize_entry(entry: &str) -> &str {
    entry.trim_start_matches("./").trim_end_matches('/')
}

fn update_summary(step: &PlanStep) -> PackageUpdate {
    let (action, from_version) = match &step.action {
        PlanAction::Install => ("install", None),
        PlanAction::Update { from } => ("update", Some(from.to_string())),
        PlanAction::Downgrade { from } => ("downgrade", Some(from.to_string())),
        PlanAction::Reinstall => ("reinstall", None),
    };
    PackageUpdate {
        id: step.id.clone(),
        name: step.name.clone(),
        kind: label(&step.kind),
        action: action.to_owned(),
        from_version,
        version: step.version.to_string(),
        download_bytes: step.artifact.size,
    }
}

fn installed_summary(package: &InstalledPackage) -> PackageSummary {
    PackageSummary {
        id: package.id.clone(),
        name: Some(package.name.clone()),
        kind: Some(label(&package.kind)),
        selection: Some(label(&package.selection)),
        state: PackageState::Installed,
        installed_version: Some(package.version.to_string()),
        previous_version: package.previous_version.as_ref().map(ToString::to_string),
        installed_at: Some(rfc3339(package.installed_at)),
        reason: None,
        available_version: None,
    }
}

fn validate_import_catalog(
    source: &LocalImportSourceConfig,
    catalog: &Catalog,
) -> Result<(), ControlError> {
    for package in &catalog.packages {
        if !package.id.starts_with(&source.package_prefix)
            || package.selection != Selection::Optional
            || matches!(package.kind, PackageKind::Runtime | PackageKind::Supervisor)
            || package.versions.len() != 1
        {
            return Err(error(
                ControlErrorCode::CatalogInvalid,
                format!(
                    "local import package {:?} must have one version, be optional, use the reserved namespace, and not be a runtime or supervisor",
                    package.id
                ),
            ));
        }
    }
    Ok(())
}

/// The snake_case wire name of a package enum.
fn label(value: &impl Serialize) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default()
}

fn rfc3339(at: ::time::OffsetDateTime) -> String {
    at.format(&::time::format_description::well_known::Rfc3339)
        .unwrap_or_default()
}

fn count(steps: usize) -> u32 {
    u32::try_from(steps).unwrap_or(u32::MAX)
}

/// Map a package error to a protocol error. `fetching_catalog` marks errors
/// from fetching the catalog, whose download failures mean the catalog is
/// unavailable rather than a package download failed.
fn map_error(failure: PackageError, fetching_catalog: bool) -> ControlError {
    let code = match &failure {
        PackageError::Cancelled => ControlErrorCode::OperationCancelled,
        PackageError::Download(_) if fetching_catalog => ControlErrorCode::CatalogUnavailable,
        PackageError::InvalidCatalog(_)
        | PackageError::UntrustedCatalog(_)
        | PackageError::CatalogExpired(_)
        | PackageError::CatalogRollback { .. } => ControlErrorCode::CatalogInvalid,
        PackageError::Json { .. } if fetching_catalog => ControlErrorCode::CatalogInvalid,
        PackageError::UnknownPackage(_)
        | PackageError::NotInstalled(_)
        | PackageError::UnsupportedTarget { .. } => ControlErrorCode::PackageNotFound,
        PackageError::NoRollbackTarget(_) => ControlErrorCode::PackageNotFound,
        PackageError::Resolution(_) | PackageError::RemovalRefused { .. } => {
            ControlErrorCode::DependencyConflict
        }
        PackageError::Configuration(_) => ControlErrorCode::PackagesNotConfigured,
        PackageError::Json { .. } => ControlErrorCode::InternalError,
        PackageError::Download(_)
        | PackageError::Verification(_)
        | PackageError::UnsafeArchive { .. }
        | PackageError::Archive(_)
        | PackageError::ActivationRejected(_)
        | PackageError::Io { .. } => ControlErrorCode::PackageOperationFailed,
    };
    error(code, failure.to_string())
}

fn error(code: ControlErrorCode, message: impl Into<String>) -> ControlError {
    ControlError {
        code,
        message: message.into(),
    }
}

fn internal() -> ControlError {
    error(
        ControlErrorCode::InternalError,
        "package state is unavailable",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logging::RotatingFile;
    use miax_supervisor_protocol::PackageSpec;
    use serde_json::json;
    use std::fs;

    fn imported_catalog(id: &str, kind: &str, selection: &str) -> Catalog {
        serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "generated_at": "2026-01-01T00:00:00Z",
            "sequence": 1,
            "channels": {"stable": {}},
            "packages": [{
                "id": id, "name": "Example", "kind": kind, "selection": selection,
                "versions": [{"version": "1.0.0", "channels": ["stable"], "artifacts": {}}]
            }]
        }))
        .unwrap()
    }

    #[test]
    fn imports_cannot_claim_other_namespaces_or_replace_supervision() {
        let source = LocalImportSourceConfig {
            directory: "/tmp/import".into(),
            package_prefix: "speech-upstream-".into(),
        };
        assert!(
            validate_import_catalog(
                &source,
                &imported_catalog("speech-upstream-model", "model", "optional")
            )
            .is_ok()
        );
        for (id, kind, selection) in [
            ("other-model", "model", "optional"),
            ("speech-upstream-model", "model", "mandatory"),
            ("speech-upstream-runtime", "runtime", "optional"),
            ("speech-upstream-supervisor", "supervisor", "optional"),
        ] {
            assert!(
                validate_import_catalog(&source, &imported_catalog(id, kind, selection)).is_err()
            );
        }
    }

    #[test]
    fn import_command_requires_the_selected_manifest_and_never_uses_the_primary_source() {
        let root = std::env::temp_dir().join(format!("miax-import-service-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let primary = root.join("primary");
        let imported = root.join("imported");
        let payload_hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        for (directory, packages, format) in [
            (&primary, json!([]), "miax-local-bundle/1"),
            (
                &imported,
                json!([{
                    "id": "speech-upstream-model", "name": "Model",
                    "kind": "model", "selection": "optional",
                    "versions": [{
                        "version": "1.0.0", "channels": ["stable"],
                        "artifacts": {
                            (current_target()): {
                                "url": "payload", "sha256": payload_hash,
                                "size": 3, "format": "file", "entry": "model"
                            }
                        }
                    }]
                }]),
                "miax-local-import/1",
            ),
        ] {
            fs::create_dir(&directory).unwrap();
            fs::write(directory.join("payload"), b"abc").unwrap();
            let mut manifest = json!({
                "format": format,
                "catalog": {
                    "schema_version": 1, "generated_at": "2026-01-01T00:00:00Z",
                    "sequence": 1, "channels": {"stable": {}}, "packages": packages
                }
            });
            if format == "miax-local-bundle/1" {
                manifest["bootstrap"] =
                    json!({"path": "payload", "sha256": payload_hash, "size": 3});
            }
            fs::write(
                directory.join("bundle.json"),
                serde_json::to_vec(&manifest).unwrap(),
            )
            .unwrap();
        }
        let config: PackagesConfig = serde_json::from_value(json!({
            "components_directory": root.join("components"),
            "local_bundle_directory": primary,
            "local_import_sources": {
                "speech": {"directory": imported, "package_prefix": "speech-upstream-"}
            }
        }))
        .unwrap();
        let state = StateStore::open(&root.join("state")).unwrap();
        let handover = Arc::new(Handover::from_environment(
            state.clone(),
            Arc::new(AtomicBool::new(false)),
        ));
        let log = Logger::new(RotatingFile::open(root.join("test.log"), 1024 * 1024, 1).unwrap());
        let service =
            PackageService::new(&config, &state, Arc::clone(&handover), log.clone()).unwrap();
        let spec = PackageSpec {
            id: "speech-upstream-model".into(),
            version: None,
        };
        let bundle_hash = miax_supervisor_packages::local::LocalImport::open(&imported)
            .unwrap()
            .sha256;
        service.handle.block_on(async {
            assert!(
                service
                    .inner
                    .run(
                        Uuid::new_v4(),
                        Job::Install(InstallParams {
                            packages: vec![spec.clone()],
                            channel: None,
                        }),
                    )
                    .await
                    .is_err()
            );
            let wrong_manifest = Job::InstallLocalImport(InstallLocalImportParams {
                source: "speech".into(),
                bundle_sha256: "0".repeat(64),
                packages: vec![spec.clone()],
                channel: None,
                operation_id: None,
            });
            let failure = match service.inner.run(Uuid::new_v4(), wrong_manifest).await {
                Err(failure) => failure,
                Ok(_) => panic!("a changed manifest must not be installed"),
            };
            assert_eq!(failure.code, ControlErrorCode::CatalogInvalid);
            assert!(
                service
                    .inner
                    .manager
                    .inventory()
                    .unwrap()
                    .packages
                    .is_empty()
            );
            let selected = Job::InstallLocalImport(InstallLocalImportParams {
                source: "speech".into(),
                bundle_sha256: bundle_hash.clone(),
                packages: vec![spec.clone()],
                channel: None,
                operation_id: None,
            });
            assert!(service.inner.run(Uuid::new_v4(), selected).await.is_ok());
            let inventory = service.inner.manager.inventory().unwrap();
            let model = inventory.get("speech-upstream-model").unwrap();
            assert_eq!(fs::read(model.path.join("model")).unwrap(), b"abc");

            let source = service.inner.local_import_sources.get("speech").unwrap();
            let plan = service
                .inner
                .plan_install(
                    &InstallParams {
                        packages: vec![spec],
                        channel: None,
                    },
                    Some((source, &bundle_hash)),
                )
                .await
                .unwrap();
            assert!(plan.is_empty());
            let manifest_path = imported.join("bundle.json");
            let original = fs::read(&manifest_path).unwrap();
            let mut changed = original.clone();
            changed.push(b'\n');
            fs::write(&manifest_path, changed).unwrap();
            let failure = match service
                .inner
                .apply(
                    Uuid::new_v4(),
                    plan,
                    true,
                    Some((&source.directory, &bundle_hash)),
                )
                .await
            {
                Err(failure) => failure,
                Ok(_) => panic!("a changed empty plan must not succeed"),
            };
            assert_eq!(failure.code, ControlErrorCode::CatalogInvalid);
            fs::write(&manifest_path, original).unwrap();

            let replacement_hash = "cb8379ac2098aa165029e3938a51da0bcecfc008fd6795f401178647f96c5b34";
            fs::write(imported.join("payload"), b"def").unwrap();
            let mut manifest: serde_json::Value =
                serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
            manifest["catalog"]["packages"][0]["versions"][0]["artifacts"][current_target()]
                ["sha256"] = json!(replacement_hash);
            fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
            let replacement = Job::InstallLocalImport(InstallLocalImportParams {
                source: "speech".into(),
                bundle_sha256: miax_supervisor_packages::local::LocalImport::open(&imported)
                    .unwrap()
                    .sha256,
                packages: vec![PackageSpec {
                    id: "speech-upstream-model".into(),
                    version: None,
                }],
                channel: None,
                operation_id: None,
            });
            assert!(service.inner.run(Uuid::new_v4(), replacement).await.is_ok());
            let inventory = service.inner.manager.inventory().unwrap();
            let model = inventory.get("speech-upstream-model").unwrap();
            assert_eq!(fs::read(model.path.join("model")).unwrap(), b"def");
        });
        let operation_id = Uuid::new_v4();
        let command = CommandParams::InstallLocalImport(InstallLocalImportParams {
            source: "speech".into(),
            bundle_sha256: miax_supervisor_packages::local::LocalImport::open(&imported)
                .unwrap()
                .sha256,
            packages: vec![PackageSpec {
                id: "speech-upstream-model".into(),
                version: None,
            }],
            channel: None,
            operation_id: Some(operation_id),
        });
        assert_eq!(
            service
                .start_operation(ControlCommand::InstallLocalImport, command.clone())
                .unwrap(),
            operation_id
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while service.status().busy.is_some() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(service.status().busy.is_none(), "import did not finish");
        assert_eq!(
            service.get_operation(operation_id).unwrap().state,
            OperationState::Succeeded
        );
        let duplicate = service
            .start_operation(ControlCommand::InstallLocalImport, command.clone())
            .unwrap_err();
        assert_eq!(duplicate.code, ControlErrorCode::InvalidRequest);

        service.shutdown();
        drop(service);
        let restarted = PackageService::new(&config, &state, handover, log).unwrap();
        restarted.recover();
        assert_eq!(
            restarted.get_operation(operation_id).unwrap().state,
            OperationState::Succeeded
        );
        let duplicate = restarted
            .start_operation(ControlCommand::InstallLocalImport, command)
            .unwrap_err();
        assert_eq!(duplicate.code, ControlErrorCode::InvalidRequest);
        restarted.shutdown();
        fs::remove_dir_all(root).unwrap();
    }
}
