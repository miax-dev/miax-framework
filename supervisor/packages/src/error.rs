use std::io;
use std::path::PathBuf;

pub type Result<T, E = PackageError> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum PackageError {
    #[error(
        "package operation cancelled before activation; previously committed packages remain installed"
    )]
    Cancelled,
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid JSON in {context}: {source}")]
    Json {
        context: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid catalog: {0}")]
    InvalidCatalog(String),
    #[error("catalog signature rejected: {0}")]
    UntrustedCatalog(String),
    #[error("catalog expired at {0}")]
    CatalogExpired(String),
    #[error("catalog sequence {received} is older than accepted sequence {accepted}")]
    CatalogRollback { received: u64, accepted: u64 },
    #[error("download failed: {0}")]
    Download(String),
    #[error("artifact verification failed: {0}")]
    Verification(String),
    #[error("unsafe archive entry {entry}: {reason}")]
    UnsafeArchive { entry: String, reason: String },
    #[error("archive error: {0}")]
    Archive(String),
    #[error("package {0} is not in the catalog")]
    UnknownPackage(String),
    #[error("package {0} is not installed")]
    NotInstalled(String),
    #[error("dependency resolution failed: {0}")]
    Resolution(String),
    #[error("no artifact of {package} {version} for target {target}")]
    UnsupportedTarget {
        package: String,
        version: String,
        target: String,
    },
    #[error("package {package} cannot be removed: {reason}")]
    RemovalRefused { package: String, reason: String },
    #[error("nothing to roll back for {0}")]
    NoRollbackTarget(String),
    #[error("activation rejected: {0}")]
    ActivationRejected(String),
    #[error("invalid configuration: {0}")]
    Configuration(String),
}

impl PackageError {
    pub(crate) fn io(path: impl Into<PathBuf>, source: io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    pub(crate) fn json(context: impl Into<String>, source: serde_json::Error) -> Self {
        Self::Json {
            context: context.into(),
            source,
        }
    }
}
