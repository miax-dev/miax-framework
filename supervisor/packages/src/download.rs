//! HTTPS downloads with size caps, timeouts, progress and SHA-256 checks.

use crate::catalog::Artifact;
use crate::error::{PackageError, Result};
use crate::util::hex;
use futures_util::StreamExt;
use reqwest::redirect::Policy;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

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
        Ok(Self { client, limits })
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
            .client
            .get(fresh_url)
            .header("Cache-Control", "no-cache, no-store")
            .header("Accept", "application/json")
            .timeout(self.limits.connect_timeout + self.limits.read_timeout)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|error| {
                PackageError::Download(format!("cannot check current catalog: {error}"))
            })?;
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
        let response = self
            .client
            .get(url)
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
