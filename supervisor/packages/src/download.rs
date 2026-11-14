//! HTTPS downloads with size caps, timeouts, progress and SHA-256 checks.

use crate::catalog::Artifact;
use crate::error::{PackageError, Result};
use crate::util::hex;
use futures_util::StreamExt;
use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// Optional application-owned relay for private GitHub releases. Signed URLs
/// and publication metadata retain their original identity.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DownloadRelayConfig {
    pub origin: String,
    pub repository: String,
    pub token_file: PathBuf,
}

#[derive(Clone)]
struct Relay {
    origin: reqwest::Url,
    repository: String,
    secret: RelaySecret,
}

#[derive(Clone)]
enum RelaySecret {
    Token(reqwest::header::HeaderValue),
    File(PathBuf),
}

fn bearer(token: &str) -> Result<reqwest::header::HeaderValue> {
    if token.len() != 64
        || !token
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(PackageError::Configuration(
            "invalid download credential".into(),
        ));
    }
    let mut value = reqwest::header::HeaderValue::from_str(&format!("Bearer {token}"))
        .map_err(|_| PackageError::Configuration("invalid download credential".into()))?;
    value.set_sensitive(true);
    Ok(value)
}

impl Relay {
    fn new(origin: &str, repository: &str, secret: RelaySecret) -> Result<Self> {
        let origin = reqwest::Url::parse(origin)
            .map_err(|_| PackageError::Configuration("invalid download relay origin".into()))?;
        if origin.scheme() != "https"
            || origin.host_str().is_none()
            || !origin.username().is_empty()
            || origin.password().is_some()
            || origin.path() != "/"
            || origin.query().is_some()
            || origin.fragment().is_some()
            || repository.split('/').count() != 2
            || repository.split('/').any(|p| {
                p.is_empty()
                    || !p
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
            })
        {
            return Err(PackageError::Configuration(
                "invalid download relay configuration".into(),
            ));
        }
        Ok(Self {
            origin,
            repository: repository.into(),
            secret,
        })
    }

    fn route(&self, url: &reqwest::Url) -> Result<reqwest::Url> {
        let github = format!("/{}/releases/download/", self.repository);
        let api = format!("/repos/{}/releases/tags/", self.repository);
        let path = if url.host_str() == Some("github.com") && url.path().starts_with(&github) {
            format!("/delivery/assets/{}", &url.path()[github.len()..])
        } else if url.host_str() == Some("api.github.com") && url.path().starts_with(&api) {
            format!("/delivery/metadata/{}", &url.path()[api.len()..])
        } else {
            return Err(PackageError::Configuration(
                "download URL is outside the configured private release repository".into(),
            ));
        };
        if url.scheme() != "https"
            || url.port().is_some()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.fragment().is_some()
        {
            return Err(PackageError::Configuration(
                "unsafe private release URL".into(),
            ));
        }
        let mut result = self.origin.clone();
        result.set_path(&path);
        result.set_query(url.query());
        Ok(result)
    }

    fn authorization(&self) -> Result<reqwest::header::HeaderValue> {
        match &self.secret {
            RelaySecret::Token(value) => Ok(value.clone()),
            RelaySecret::File(path) => {
                #[cfg(not(unix))]
                {
                    let _ = path;
                    return Err(PackageError::Configuration(
                        "protected download credential files currently require Unix".into(),
                    ));
                }
                #[cfg(unix)]
                {
                    // Open without following symlinks, then inspect the opened file.
                    use std::io::Read;
                    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
                    let file = std::fs::OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_NOFOLLOW)
                        .open(path)
                        .map_err(|_| {
                            PackageError::Configuration("cannot read download credential".into())
                        })?;
                    let metadata = file.metadata().map_err(|_| {
                        PackageError::Configuration("cannot inspect download credential".into())
                    })?;
                    if !metadata.is_file()
                        || metadata.mode() & 0o777 != 0o600
                        || metadata.uid() != unsafe { libc::geteuid() }
                        || metadata.len() > 65
                    {
                        return Err(PackageError::Configuration(
                            "download credential must be an owned regular file with mode 0600"
                                .into(),
                        ));
                    }
                    let mut token = String::new();
                    file.take(66).read_to_string(&mut token).map_err(|_| {
                        PackageError::Configuration("cannot read download credential".into())
                    })?;
                    if token.len() > 65 {
                        return Err(PackageError::Configuration(
                            "invalid download credential".into(),
                        ));
                    }
                    bearer(token.trim())
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct DownloadLimits {
    pub max_catalog_bytes: u64,
    pub max_artifact_bytes: u64,
    /// Upper bound on bytes written when unpacking one artifact.
    pub max_unpacked_bytes: u64,
    pub connect_timeout: Duration,
    /// Maximum time without receiving data.
    pub read_timeout: Duration,
    /// Maximum total duration of one request.
    pub total_timeout: Duration,
}

impl Default for DownloadLimits {
    fn default() -> Self {
        Self {
            max_catalog_bytes: 8 * 1024 * 1024,
            max_artifact_bytes: 8 * 1024 * 1024 * 1024,
            max_unpacked_bytes: 32 * 1024 * 1024 * 1024,
            connect_timeout: Duration::from_secs(30),
            read_timeout: Duration::from_secs(60),
            total_timeout: Duration::from_secs(4 * 60 * 60),
        }
    }
}

#[derive(Clone)]
pub struct Downloader {
    client: reqwest::Client,
    relay_client: reqwest::Client,
    relay: Option<Relay>,
    limits: DownloadLimits,
}

impl Downloader {
    pub fn new(limits: DownloadLimits, user_agent: &str) -> Result<Self> {
        let client = reqwest::Client::builder()
            .user_agent(user_agent)
            .https_only(true)
            .redirect(Policy::custom(|attempt| {
                if attempt.previous().len() >= 10 {
                    attempt.error("too many redirects")
                } else if attempt.url().scheme() != "https" {
                    attempt.error("redirect to a non-https URL")
                } else {
                    attempt.follow()
                }
            }))
            .connect_timeout(limits.connect_timeout)
            .read_timeout(limits.read_timeout)
            .timeout(limits.total_timeout)
            .build()
            .map_err(|error| {
                PackageError::Download(format!("cannot create HTTP client: {error}"))
            })?;
        let relay_client = reqwest::Client::builder()
            .user_agent(user_agent)
            .https_only(true)
            .redirect(Policy::none())
            .connect_timeout(limits.connect_timeout)
            .read_timeout(limits.read_timeout)
            .timeout(limits.total_timeout)
            .build()
            .map_err(|error| {
                PackageError::Download(format!("cannot create relay client: {error}"))
            })?;
        Ok(Self {
            client,
            relay_client,
            relay: None,
            limits,
        })
    }

    pub fn with_relay(mut self, origin: &str, repository: &str, token: &str) -> Result<Self> {
        self.relay = Some(Relay::new(
            origin,
            repository,
            RelaySecret::Token(bearer(token)?),
        )?);
        Ok(self)
    }

    pub fn with_relay_file(mut self, config: &DownloadRelayConfig) -> Result<Self> {
        if !config.token_file.is_absolute() {
            return Err(PackageError::Configuration(
                "download credential path must be absolute".into(),
            ));
        }
        self.relay = Some(Relay::new(
            &config.origin,
            &config.repository,
            RelaySecret::File(config.token_file.clone()),
        )?);
        Ok(self)
    }

    fn request(&self, url: reqwest::Url) -> Result<reqwest::RequestBuilder> {
        match &self.relay {
            Some(relay) => Ok(self
                .relay_client
                .get(relay.route(&url)?)
                .header(reqwest::header::AUTHORIZATION, relay.authorization()?)),
            None => Ok(self.client.get(url)),
        }
    }
    pub fn limits(&self) -> &DownloadLimits {
        &self.limits
    }

    /// Fetch the signed catalog envelope bytes.
    pub async fn fetch_catalog(&self, url: &str) -> Result<Vec<u8>> {
        let publication = github_publication_url(url)?;
        let expected = if let Some((api, name)) = publication {
            let metadata = self.fetch_document(&api).await?;
            Some(published_digest(&metadata, &name, url)?)
        } else {
            None
        };
        let bytes = self.fetch_document(url).await?;
        if let Some(expected) = expected {
            verify_publication(&bytes, &expected)?;
        }
        Ok(bytes)
    }

    async fn fetch_document(&self, url: &str) -> Result<Vec<u8>> {
        require_https(url)?;
        let mut fresh_url =
            reqwest::Url::parse(url).map_err(|error| PackageError::Download(error.to_string()))?;
        fresh_url
            .query_pairs_mut()
            .append_pair("miax_check", &uuid::Uuid::new_v4().to_string());
        let response = self
            .request(fresh_url)?
            .header("Cache-Control", "no-cache, no-store")
            .header("Accept", "application/json")
            .timeout(self.limits.connect_timeout + self.limits.read_timeout)
            .send()
            .await
            .map_err(|error| {
                PackageError::Download(format!(
                    "cannot check current catalog: {}",
                    error.without_url()
                ))
            })?;
        if !response.status().is_success() {
            return Err(PackageError::Download(format!(
                "cannot check current catalog: HTTP {}",
                response.status()
            )));
        }
        let limit = self.limits.max_catalog_bytes;
        if response
            .content_length()
            .is_some_and(|length| length > limit)
        {
            return Err(PackageError::Download(format!(
                "catalog exceeds {limit} bytes"
            )));
        }

        let mut body = Vec::new();
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| PackageError::Download(error.to_string()))?;
            if body.len() as u64 + chunk.len() as u64 > limit {
                return Err(PackageError::Download(format!(
                    "catalog exceeds {limit} bytes"
                )));
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body)
    }
}

fn verify_publication(bytes: &[u8], expected: &str) -> Result<()> {
    if crate::util::sha256_hex(bytes) != expected {
        return Err(PackageError::UntrustedCatalog(
            "catalog does not match the current GitHub publication; try checking again".into(),
        ));
    }
    Ok(())
}

/// GitHub's live HTTPS API is the publication authority, independently of the
/// release download CDN. This does not claim freshness against a compromised
/// GitHub account or TLS authority.
fn github_publication_url(url: &str) -> Result<Option<(String, String)>> {
    let url =
        reqwest::Url::parse(url).map_err(|error| PackageError::Configuration(error.to_string()))?;
    if url.host_str() != Some("github.com") {
        return Ok(None);
    }
    let parts: Vec<_> = url.path_segments().into_iter().flatten().collect();
    match parts.as_slice() {
        [owner, repo, "releases", "download", tag, asset]
            if !owner.is_empty() && !repo.is_empty() && !tag.is_empty() && !asset.is_empty() =>
        {
            Ok(Some((
                format!("https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}"),
                asset.to_string(),
            )))
        }
        _ => Err(PackageError::Configuration(
            "GitHub catalog URL must name a release asset".into(),
        )),
    }
}

fn published_digest(metadata: &[u8], name: &str, download_url: &str) -> Result<String> {
    let release: serde_json::Value = serde_json::from_slice(metadata)
        .map_err(|error| PackageError::json("GitHub publication", error))?;
    let asset = release["assets"]
        .as_array()
        .and_then(|assets| {
            assets.iter().find(|asset| {
                asset["name"].as_str() == Some(name)
                    && asset["state"].as_str() == Some("uploaded")
                    && asset["browser_download_url"].as_str() == Some(download_url)
            })
        })
        .ok_or_else(|| {
            PackageError::UntrustedCatalog("catalog is not currently published on GitHub".into())
        })?;
    let digest = asset["digest"]
        .as_str()
        .and_then(|digest| digest.strip_prefix("sha256:"))
        .filter(|digest| crate::util::is_sha256_hex(digest))
        .ok_or_else(|| {
            PackageError::UntrustedCatalog(
                "GitHub did not provide the catalog publication checksum; nothing was installed"
                    .into(),
            )
        })?;
    Ok(digest.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_download_does_not_match_current_publication() {
        let current = crate::util::sha256_hex(b"current envelope");
        assert!(verify_publication(b"current envelope", &current).is_ok());
        assert!(verify_publication(b"old but validly signed envelope", &current).is_err());
    }

    #[test]
    fn resolves_publication_authority_and_requires_asset_digest() {
        let url = "https://github.com/acme/downloads/releases/download/catalog/catalog.json";
        assert_eq!(
            github_publication_url(url).unwrap().unwrap().0,
            "https://api.github.com/repos/acme/downloads/releases/tags/catalog"
        );
        let digest = "a".repeat(64);
        let metadata = serde_json::json!({"assets": [{
            "name": "catalog.json", "state": "uploaded", "browser_download_url": url,
            "digest": format!("sha256:{digest}")
        }]});
        assert_eq!(
            published_digest(&serde_json::to_vec(&metadata).unwrap(), "catalog.json", url).unwrap(),
            digest
        );
        let mut missing = metadata.clone();
        missing["assets"][0]["digest"] = serde_json::Value::Null;
        assert!(
            published_digest(&serde_json::to_vec(&missing).unwrap(), "catalog.json", url).is_err()
        );
        assert!(
            published_digest(&serde_json::to_vec(&metadata).unwrap(), "other.json", url).is_err()
        );
    }
}
impl Downloader {
    /// Download an artifact to `destination`, verifying its declared size and
    /// SHA-256. `progress` receives `(received, total)` bytes. The file is
    /// removed when the download or the verification fails.
    pub async fn download_artifact(
        &self,
        artifact: &Artifact,
        destination: &Path,
        progress: &(dyn Fn(u64, u64) + Send + Sync),
    ) -> Result<()> {
        let result = self.download_inner(artifact, destination, progress).await;
        if result.is_err() {
            let _ = tokio::fs::remove_file(destination).await;
        }
        result
    }

    async fn download_inner(
        &self,
        artifact: &Artifact,
        destination: &Path,
        progress: &(dyn Fn(u64, u64) + Send + Sync),
    ) -> Result<()> {
        require_https(&artifact.url)?;
        let expected = artifact.size;
        if expected > self.limits.max_artifact_bytes {
            return Err(PackageError::Download(format!(
                "artifact size {expected} exceeds limit {}",
                self.limits.max_artifact_bytes
            )));
        }
        let response = self.get(&artifact.url).await?;
        if response
            .content_length()
            .is_some_and(|length| length != expected)
        {
            return Err(PackageError::Verification(format!(
                "server reports {} bytes, catalog declares {expected}",
                response.content_length().unwrap_or_default()
            )));
        }
        let mut file = tokio::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(destination)
            .await
            .map_err(|error| PackageError::io(destination, error))?;
        let mut hasher = Sha256::new();
        let mut received = 0u64;
        progress(0, expected);
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| PackageError::Download(error.to_string()))?;
            received += chunk.len() as u64;
            if received > expected {
                return Err(PackageError::Verification(format!(
                    "artifact is larger than the declared {expected} bytes"
                )));
            }
            hasher.update(&chunk);
            file.write_all(&chunk)
                .await
                .map_err(|error| PackageError::io(destination, error))?;
            progress(received, expected);
        }
        if received != expected {
            return Err(PackageError::Verification(format!(
                "received {received} bytes, expected {expected}"
            )));
        }
        let digest = hex(&hasher.finalize());
        if digest != artifact.sha256 {
            return Err(PackageError::Verification(format!(
                "sha256 mismatch: expected {}, got {digest}",
                artifact.sha256
            )));
        }
        file.sync_all()
            .await
            .map_err(|error| PackageError::io(destination, error))?;
        Ok(())
    }

    async fn get(&self, url: &str) -> Result<reqwest::Response> {
        let parsed = reqwest::Url::parse(url)
            .map_err(|_| PackageError::Configuration("invalid artifact URL".into()))?;
        let response = self
            .request(parsed)?
            .send()
            .await
            .map_err(|error| PackageError::Download(error.without_url().to_string()))?;
        let status = response.status();
        if !status.is_success() {
            return Err(PackageError::Download(format!("HTTP status {status}")));
        }
        Ok(response)
    }
}

fn require_https(url: &str) -> Result<()> {
    if url.starts_with("https://") {
        Ok(())
    } else {
        Err(PackageError::Download("only https URLs are allowed".into()))
    }
}

#[cfg(test)]
mod relay_tests {
    use super::*;

    fn relay() -> Relay {
        Relay::new(
            "https://downloads.example.org",
            "example/private",
            RelaySecret::Token(bearer(&"a".repeat(64)).unwrap()),
        )
        .unwrap()
    }

    #[test]
    fn relay_routes_only_configured_release_assets_and_metadata() {
        let relay = relay();
        for (source, destination) in [
            (
                "https://github.com/example/private/releases/download/catalog/catalog.json",
                "https://downloads.example.org/delivery/assets/catalog/catalog.json",
            ),
            (
                "https://api.github.com/repos/example/private/releases/tags/catalog?fresh=123",
                "https://downloads.example.org/delivery/metadata/catalog?fresh=123",
            ),
        ] {
            assert_eq!(
                relay
                    .route(&reqwest::Url::parse(source).unwrap())
                    .unwrap()
                    .as_str(),
                destination
            );
        }
        for url in [
            "https://github.com/example/other/releases/download/catalog/catalog.json",
            "https://attacker.example/releases/download/catalog/catalog.json",
            "http://github.com/example/private/releases/download/catalog/catalog.json",
            "https://user:secret@github.com/example/private/releases/download/catalog/catalog.json",
            "https://api.github.com/repos/example/private/releases/latest",
        ] {
            assert!(relay.route(&reqwest::Url::parse(url).unwrap()).is_err());
        }
        assert!(relay.authorization().unwrap().is_sensitive());
    }

    #[cfg(unix)]
    #[test]
    fn relay_rejects_unsafe_token_files_and_rereads_replacements() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let directory = std::env::temp_dir().join(format!("miax-relay-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("credential");
        std::fs::write(&path, "a".repeat(64)).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let relay = Relay::new(
            "https://downloads.example.org",
            "example/private",
            RelaySecret::File(path.clone()),
        )
        .unwrap();
        assert!(relay.authorization().is_err());
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            relay.authorization().unwrap(),
            format!("Bearer {}", "a".repeat(64))
        );
        std::fs::write(&path, "b".repeat(64)).unwrap();
        assert_eq!(
            relay.authorization().unwrap(),
            format!("Bearer {}", "b".repeat(64))
        );
        let link = directory.join("link");
        symlink(&path, &link).unwrap();
        let linked = Relay::new(
            "https://downloads.example.org",
            "example/private",
            RelaySecret::File(link.clone()),
        )
        .unwrap();
        assert!(linked.authorization().is_err());
        std::fs::write(&path, "b".repeat(128)).unwrap();
        assert!(relay.authorization().is_err());
        std::fs::remove_file(link).unwrap();
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(directory).unwrap();
    }
}
