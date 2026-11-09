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
use crate::runtime::{RuntimeManager, SUPERVISOR_VERSION};
use crate::state::StateStore;
use miax_supervisor_packages::{
    ActivationGuard, Catalog, ComponentState, DetectionDepth, InstallManifest, InstalledPackage,
    ManifestEntry, PackageError, PackageKind, PackageManager, PackageManagerOptions,
    PackagesConfig, Plan, PlanAction, PlanStep, ProgressEvent, ResolveRequest, VerifiedCatalog,
    current_target,
};
use miax_supervisor_protocol::{
    CatalogSummary, CheckUpdatesParams, CommandParams, ControlCommand, ControlError,
    ControlErrorCode, ControlResponse, InstallParams, OperationResult, OperationSnapshot,
    OperationState, PackageIdParams, PackageState, PackageSummary, PackageUpdate, PackagesStatus,
    ProgressPercentage, UpdateParams,
};
use semver::{Version, VersionReq};
use serde::Serialize;
use std::collections::HashMap;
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
    runtime_package: Option<String>,
    runtime: OnceLock<Arc<RuntimeManager>>,
    handover: Arc<Handover>,
    log: Logger,
    operations: Mutex<HashMap<Uuid, OperationSnapshot>>,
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
        let supervisor_version = Version::parse(SUPERVISOR_VERSION)
            .map_err(|error| format!("invalid supervisor version: {error}"))?;
        let channel = config
            .channel
            .clone()
            .unwrap_or_else(|| DEFAULT_CHANNEL.to_owned());
        let manager = PackageManager::new(PackageManagerOptions {
            components_directory: config.components_directory.clone(),
            state_directory: state.path("packages"),
            catalog_url: config.catalog_url.clone(),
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
                runtime_package: config.runtime_package.clone(),
                runtime: OnceLock::new(),
                handover,
                log,
                operations: Mutex::new(HashMap::new()),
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
                Err(error) => inner
                    .log
                    .error(&format!("cannot recover package operations: {error}")),
            }
            inner.align_supervisor_package().await;
            inner.recount_updates();
        });
    }

    /// Give the service the runtime it suspends around runtime package
    /// changes.
    pub fn attach_runtime(&self, runtime: Arc<RuntimeManager>) {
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
        let job = match (command, params) {
            (ControlCommand::Install, CommandParams::Install(params)) => Job::Install(params),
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
        let operation_id = Uuid::new_v4();
        {
            let mut busy = self.inner.busy.lock().map_err(|_| internal())?;
            if let Some(current) = *busy {
                return Err(error(
                    ControlErrorCode::PackageBusy,
                    format!("package operation {current} is still running"),
                ));
            }
            *busy = Some(operation_id);
        }
        if let Ok(mut operations) = self.inner.operations.lock() {
            operations.insert(
                operation_id,
                OperationSnapshot {
                    operation_id,
                    state: OperationState::Accepted,
                    sequence: 0,
                    percentage: None,
                    message: None,
                    result: None,
                },
            );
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
                expires_at: Some(rfc3339(verified.catalog.expires_at)),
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
        let catalog = self
            .manager
            .refresh_catalog()
            .await
            .map_err(|failure| map_error(failure, true))?;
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
                let plan = self.plan_install(&params).await?;
                self.apply(operation_id, plan, true).await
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
                self.apply(operation_id, plan, explicit).await
            }
            Job::Remove(params) => self.remove(operation_id, &params.id).await,
            Job::Rollback(params) => self.rollback(operation_id, &params.id).await,
        }
    }

    async fn plan_install(&self, params: &InstallParams) -> Result<Plan, ControlError> {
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
        let catalog = self.catalog().await?;
        // Damaged packages are reinstalled when requested again.
        let damaged: Vec<String> = self
            .manager
            .detect(DetectionDepth::Quick)
            .await
            .map_err(|failure| map_error(failure, false))?
            .into_iter()
            .filter(|status| status.state == ComponentState::Damaged)
            .map(|status| status.id)
            .filter(|id| requested.iter().any(|(requested, _)| requested == id))
            .collect();
        self.resolve(&catalog.catalog, channel, requested, false, damaged)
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
        self.manager
            .fresh_catalog()
            .await
            .map_err(|failure| map_error(failure, true))
    }

    /// Execute a plan. `explicit` marks a user-chosen supervisor version that
    /// may be retried even if the launcher recorded it as failed.
    async fn apply(
        &self,
        operation_id: Uuid,
        plan: Plan,
        explicit: bool,
    ) -> Result<Outcome, ControlError> {
        if plan.is_empty() {
            return Ok(Outcome {
                packages: Vec::new(),
                message: Some("Everything is up to date".to_owned()),
                switch: None,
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
        let installed = self
            .manager
            .execute(&plan, &guard, &|event| tracker.event(event))
            .await
            .map_err(|failure| map_error(failure, false))?;
        let switch = plan
            .steps
            .iter()
            .filter(|step| step.kind == PackageKind::Supervisor)
            .filter_map(|step| installed.iter().find(|package| package.id == step.id))
            .next_back()
            .and_then(|package| self.switch_request(package, explicit));
        Ok(Outcome {
            packages: installed.iter().map(installed_summary).collect(),
            message: None,
            switch,
        })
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
            let restored = self.manager.rollback(id).await;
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
        if Version::parse(SUPERVISOR_VERSION).ok().as_ref() == Some(&package.version) {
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

    /// Publish the result, then hand over to a newly activated supervisor.
    async fn complete(&self, operation_id: Uuid, outcome: Result<Outcome, ControlError>) {
        let (result, switch) = match outcome {
            Ok(mut outcome) => {
                let switch = outcome.switch.take();
                if let Some(request) = &switch {
                    outcome.message = Some(if self.handover.launched_by_launcher() {
                        format!(
                            "Supervisor {} installed; the supervisor restarts into it now",
                            request.version
                        )
                    } else {
                        format!(
                            "Supervisor {} installed; it is used after the next supervisor restart",
                            request.version
                        )
                    });
                }
                (Ok(outcome), switch)
            }
            Err(failure) => (Err(failure), None),
        };
        if let Err(failure) = &result {
            self.log.warn(&format!(
                "package operation {operation_id} failed: {}",
                failure.message
            ));
        }
        self.recount_updates();
        let runtime = self
            .runtime
            .get()
            .and_then(|runtime| runtime.status_report())
            .map(|report| report.runtime);
        if let Ok(mut operations) = self.operations.lock()
            && let Some(operation) = operations.get_mut(&operation_id)
        {
            operation.sequence += 1;
            match result {
                Ok(outcome) => {
                    operation.state = OperationState::Succeeded;
                    operation.percentage = ProgressPercentage::try_from(100).ok();
                    if outcome.message.is_some() {
                        operation.message = outcome.message;
                    }
                    operation.result = Some(OperationResult::Succeeded {
                        runtime,
                        packages: Some(outcome.packages),
                    });
                }
                Err(failure) => {
                    operation.state = OperationState::Failed;
                    operation.message = Some(failure.message.clone());
                    operation.result = Some(OperationResult::Failed { error: failure });
                }
            }
        }
        if let Ok(mut busy) = self.busy.lock() {
            *busy = None;
        }
        let Some(request) = switch else {
            return;
        };
        if !self.handover.launched_by_launcher() {
            self.log.info(&format!(
                "supervisor {} installed; not started by miax-launcher, so it takes effect on the next restart",
                request.version
            ));
            return;
        }
        tokio::time::sleep(HANDOVER_GRACE).await;
        match self.handover.request_supervisor_switch_with(&request) {
            Ok(()) => self.log.info(&format!(
                "handing over to supervisor {} at {}",
                request.version,
                request.path.display()
            )),
            Err(failure) => self.log.error(&format!(
                "cannot request the switch to supervisor {}: {failure}",
                request.version
            )),
        }
    }

    /// After a launcher rollback the package `current` link still names the
    /// rejected version; roll the package back so inventory and pruning match
    /// the running supervisor.
    async fn align_supervisor_package(&self) {
        if !self.handover.launched_by_launcher() {
            return;
        }
        let Ok(running) = Version::parse(SUPERVISOR_VERSION) else {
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
                    && package.version != running
                    && package.previous_version.as_ref() == Some(&running)
            })
            .map(|package| package.id.clone())
            .collect();
        for id in stale {
            match self.manager.rollback(&id).await {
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

    fn runtime_manager(&self) -> Option<Arc<RuntimeManager>> {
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
