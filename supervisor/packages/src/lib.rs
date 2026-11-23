//! Signed package catalogs, verified downloads and staged component
//! installation for optional MIAX supervisors.
//!
//! The crate is application-neutral: the application supplies the trusted
//! catalog keys, the catalog URL, the channel and the directories. See
//! `docs/package-catalog.md` for the catalog format and the on-disk layout.

pub mod archive;
pub mod catalog;
pub mod download;
pub mod error;
pub mod install;
pub mod inventory;
pub mod journal;
pub mod local;
pub mod manager;
pub mod platform;
pub mod resolve;
pub mod trust;
mod util;

pub use archive::ManifestEntry;
pub use catalog::{
    ArchiveFormat, Artifact, Catalog, ChannelInfo, ContentEntry, ContentKind, Dependency,
    PackageEntry, PackageKind, PackageVersion, Selection,
};
pub use download::{DownloadLimits, Downloader};
pub use error::{PackageError, Result};
pub use install::{ActivatedInstall, Installer, PendingInstall, StagedInstall};
pub use inventory::{
    ComponentState, ComponentStatus, DetectionDepth, InstallManifest, InstalledPackage, Inventory,
    detect,
};
pub use journal::{Journal, JournalPhase, JournalRecord, OperationKind};
pub use manager::{
    ActivationGuard, LocalImportSourceConfig, NoActivationGuard, PackageManager,
    PackageManagerOptions, PackagesConfig, ProgressEvent, RecoveredOperation, RecoveryReport,
    TrustedKeyConfig,
};
pub use platform::current_target;
pub use resolve::{Plan, PlanAction, PlanStep, ResolveRequest, check_updates, resolve};
pub use trust::{
    CatalogState, KeyFile, SIGNATURE_CONTEXT, SIGNED_CATALOG_FORMAT, SignedCatalog, TrustedKey,
    TrustedKeys, VerifiedCatalog, derive_key_id, sign_catalog,
};
