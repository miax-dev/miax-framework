//! Signed catalog envelope, trusted keys, signature, expiry and sequence checks.

use crate::catalog::Catalog;
use crate::error::{PackageError, Result};
use crate::util::{sha256_hex, write_json_atomic};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use time::OffsetDateTime;

pub const SIGNED_CATALOG_FORMAT: &str = "miax-signed-catalog/1";

/// Domain separation prefix prepended to the catalog bytes before signing.
pub const SIGNATURE_CONTEXT: &[u8] = b"miax-package-catalog-v1\n";

/// Envelope served at the catalog URL. `catalog` holds the exact catalog JSON
/// text that was signed, so no canonicalisation is needed.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SignedCatalog {
    pub format: String,
    pub key_id: String,
    /// Base64 (standard, padded) Ed25519 signature over
    /// `SIGNATURE_CONTEXT || catalog`.
    pub signature: String,
    pub catalog: String,
}

#[derive(Clone, Debug)]
pub struct TrustedKey {
    pub key_id: String,
    pub key: VerifyingKey,
}

/// Public keys the application trusts. Several keys may be active during
/// rotation; the envelope's `key_id` selects one.
#[derive(Clone, Debug, Default)]
pub struct TrustedKeys {
    keys: Vec<TrustedKey>,
}

impl TrustedKeys {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a key given as base64 of its 32 raw bytes.
    pub fn add_base64(&mut self, key_id: &str, public_key: &str) -> Result<()> {
        let key = decode_public_key(public_key)?;
        self.keys.retain(|existing| existing.key_id != key_id);
        self.keys.push(TrustedKey {
            key_id: key_id.to_owned(),
            key,
        });
        Ok(())
    }

    /// Build from `(key_id, base64 public key)` pairs, e.g. constants compiled
    /// into the application's supervisor build.
    pub fn from_base64_pairs(pairs: &[(&str, &str)]) -> Result<Self> {
        let mut keys = Self::new();
        for (key_id, public_key) in pairs {
            keys.add_base64(key_id, public_key)?;
        }
        Ok(keys)
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn get(&self, key_id: &str) -> Option<&TrustedKey> {
        self.keys.iter().find(|key| key.key_id == key_id)
    }
}

/// Last accepted catalog, persisted to prevent rollback to older catalogs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CatalogState {
    pub sequence: u64,
    pub sha256: String,
    pub key_id: String,
    #[serde(with = "time::serde::rfc3339")]
    pub accepted_at: OffsetDateTime,
}

impl CatalogState {
    pub fn load(path: &Path) -> Result<Option<Self>> {
        match fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|error| PackageError::json(path.display().to_string(), error)),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(PackageError::io(path, error)),
        }
    }

    pub fn store(&self, path: &Path) -> Result<()> {
        write_json_atomic(path, self)
    }
}

#[derive(Clone, Debug)]
pub struct VerifiedCatalog {
    pub catalog: Catalog,
    pub key_id: String,
    /// SHA-256 of the signed catalog text.
    pub sha256: String,
}

impl VerifiedCatalog {
    pub fn state(&self, accepted_at: OffsetDateTime) -> CatalogState {
        CatalogState {
            sequence: self.catalog.sequence,
            sha256: self.sha256.clone(),
            key_id: self.key_id.clone(),
            accepted_at,
        }
    }
}

impl SignedCatalog {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        serde_json::from_slice(bytes).map_err(|error| PackageError::json("signed catalog", error))
    }

    /// Verify signature, structure, expiry and sequence. `accepted` is the
    /// last accepted catalog state, if any.
    pub fn verify(
        &self,
        keys: &TrustedKeys,
        now: OffsetDateTime,
        accepted: Option<&CatalogState>,
    ) -> Result<VerifiedCatalog> {
        self.verify_signature(keys)?;
        let catalog = Catalog::parse(self.catalog.as_bytes())?;
        if let Some(expires) = catalog.expires_at
            && now >= expires
        {
            return Err(PackageError::CatalogExpired(
                expires
                    .format(&time::format_description::well_known::Rfc3339)
                    .unwrap_or_default(),
            ));
        }
        let sha256 = sha256_hex(self.catalog.as_bytes());
        if let Some(accepted) = accepted {
            if catalog.sequence < accepted.sequence {
                return Err(PackageError::CatalogRollback {
                    received: catalog.sequence,
                    accepted: accepted.sequence,
                });
            }
            if catalog.sequence == accepted.sequence && sha256 != accepted.sha256 {
                return Err(PackageError::UntrustedCatalog(format!(
                    "sequence {} was already accepted with different content",
                    catalog.sequence
                )));
            }
        }
        Ok(VerifiedCatalog {
            catalog,
            key_id: self.key_id.clone(),
            sha256,
        })
    }

    /// Check only the envelope format and signature.
    pub fn verify_signature(&self, keys: &TrustedKeys) -> Result<()> {
        if self.format != SIGNED_CATALOG_FORMAT {
            return Err(PackageError::UntrustedCatalog(format!(
                "unsupported envelope format {:?}",
                self.format
            )));
        }
        let key = keys.get(&self.key_id).ok_or_else(|| {
            PackageError::UntrustedCatalog(format!("unknown key_id {:?}", self.key_id))
        })?;
        let signature_bytes = BASE64
            .decode(self.signature.trim())
            .map_err(|_| PackageError::UntrustedCatalog("signature is not base64".into()))?;
        let signature = Signature::from_slice(&signature_bytes)
            .map_err(|_| PackageError::UntrustedCatalog("malformed signature".into()))?;
        key.key
            .verify(&signed_message(self.catalog.as_bytes()), &signature)
            .map_err(|_| PackageError::UntrustedCatalog("signature does not verify".into()))
    }
}

/// Sign catalog JSON text after validating its structure.
pub fn sign_catalog(catalog_json: &str, key_id: &str, key: &SigningKey) -> Result<SignedCatalog> {
    Catalog::parse(catalog_json.as_bytes())?;
    let signature = key.sign(&signed_message(catalog_json.as_bytes()));
    Ok(SignedCatalog {
        format: SIGNED_CATALOG_FORMAT.to_owned(),
        key_id: key_id.to_owned(),
        signature: BASE64.encode(signature.to_bytes()),
        catalog: catalog_json.to_owned(),
    })
}

fn signed_message(catalog: &[u8]) -> Vec<u8> {
    let mut message = Vec::with_capacity(SIGNATURE_CONTEXT.len() + catalog.len());
    message.extend_from_slice(SIGNATURE_CONTEXT);
    message.extend_from_slice(catalog);
    message
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signed(
        sequence: u64,
        expiry: Option<&str>,
        description: &str,
    ) -> (SignedCatalog, TrustedKeys) {
        let key = SigningKey::from_bytes(&[7; 32]);
        let mut keys = TrustedKeys::new();
        keys.add_base64("test", &BASE64.encode(key.verifying_key().as_bytes()))
            .unwrap();
        let mut body = serde_json::json!({
            "schema_version": 1, "generated_at": "2026-01-01T00:00:00Z",
            "sequence": sequence, "channels": {"stable": {"description": description}}, "packages": []
        });
        if let Some(expiry) = expiry {
            body["expires_at"] = expiry.into();
        }
        (sign_catalog(&body.to_string(), "test", &key).unwrap(), keys)
    }

    #[test]
    fn no_expiry_needs_no_periodic_resigning() {
        let (envelope, keys) = signed(4, None, "stable");
        let future = OffsetDateTime::from_unix_timestamp(4_000_000_000).unwrap();
        let verified = envelope.verify(&keys, future, None).unwrap();
        assert!(verified.catalog.expires_at.is_none());
    }

    #[test]
    fn explicit_legacy_expiry_is_still_enforced() {
        let (envelope, keys) = signed(4, Some("2026-01-02T00:00:00Z"), "stable");
        let future = OffsetDateTime::from_unix_timestamp(4_000_000_000).unwrap();
        assert!(matches!(
            envelope.verify(&keys, future, None),
            Err(PackageError::CatalogExpired(_))
        ));
    }

    #[test]
    fn remembered_publications_reject_rollback_and_conflicting_replay() {
        let now = OffsetDateTime::now_utc();
        let (current, keys) = signed(4, None, "stable");
        let accepted = current.verify(&keys, now, None).unwrap().state(now);
        assert!(current.verify(&keys, now, Some(&accepted)).is_ok());
        let (older, _) = signed(3, None, "stable");
        assert!(matches!(
            older.verify(&keys, now, Some(&accepted)),
            Err(PackageError::CatalogRollback { .. })
        ));
        let (conflicting, _) = signed(4, None, "different");
        assert!(matches!(
            conflicting.verify(&keys, now, Some(&accepted)),
            Err(PackageError::UntrustedCatalog(_))
        ));
    }
}

pub fn decode_public_key(text: &str) -> Result<VerifyingKey> {
    let bytes: [u8; 32] = BASE64
        .decode(text.trim())
        .ok()
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or_else(|| {
            PackageError::Configuration("public key must be base64 of 32 bytes".into())
        })?;
    VerifyingKey::from_bytes(&bytes)
        .map_err(|_| PackageError::Configuration("invalid Ed25519 public key".into()))
}

pub fn decode_secret_key(text: &str) -> Result<SigningKey> {
    let bytes: [u8; 32] = BASE64
        .decode(text.trim())
        .ok()
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or_else(|| {
            PackageError::Configuration("secret key must be base64 of 32 bytes".into())
        })?;
    Ok(SigningKey::from_bytes(&bytes))
}

/// Default key ID: the first 16 hex digits of SHA-256 of the public key.
pub fn derive_key_id(key: &VerifyingKey) -> String {
    sha256_hex(key.as_bytes())[..16].to_owned()
}

/// Key file written by `miax-catalog keygen` (secret: mode 0600).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KeyFile {
    pub algorithm: String,
    pub key_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret_key: Option<String>,
}

impl KeyFile {
    pub const ALGORITHM: &'static str = "ed25519";

    pub fn public(key_id: &str, key: &VerifyingKey) -> Self {
        Self {
            algorithm: Self::ALGORITHM.into(),
            key_id: key_id.into(),
            public_key: Some(BASE64.encode(key.as_bytes())),
            secret_key: None,
        }
    }

    pub fn secret(key_id: &str, key: &SigningKey) -> Self {
        Self {
            algorithm: Self::ALGORITHM.into(),
            key_id: key_id.into(),
            public_key: Some(BASE64.encode(key.verifying_key().as_bytes())),
            secret_key: Some(BASE64.encode(key.to_bytes())),
        }
    }

    pub fn read(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|error| PackageError::io(path, error))?;
        let file: Self = serde_json::from_slice(&bytes)
            .map_err(|error| PackageError::json(path.display().to_string(), error))?;
        if file.algorithm != Self::ALGORITHM {
            return Err(PackageError::Configuration(format!(
                "unsupported key algorithm {:?}",
                file.algorithm
            )));
        }
        Ok(file)
    }

    pub fn signing_key(&self) -> Result<SigningKey> {
        let secret = self
            .secret_key
            .as_deref()
            .ok_or_else(|| PackageError::Configuration("key file has no secret_key".into()))?;
        decode_secret_key(secret)
    }

    pub fn verifying_key(&self) -> Result<VerifyingKey> {
        match (&self.public_key, &self.secret_key) {
            (Some(public), _) => decode_public_key(public),
            (None, Some(_)) => Ok(self.signing_key()?.verifying_key()),
            (None, None) => Err(PackageError::Configuration("key file has no key".into())),
        }
    }
}
