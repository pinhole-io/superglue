//! Seal a proxy upstream API key with the gateway master key.
//!
//! Version 2 (`SGK2`) derives the AEAD key with HKDF-SHA256 using domain-separated
//! salt and info, binds the provider `slug` as AEAD associated data, and prefixes
//! the ciphertext with `SGK2`. Legacy v1 blobs (raw SHA-256, no AAD) remain
//! readable for existing databases. Callers must not log plaintext or keys.

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

use aws_lc_rs::hkdf::{HKDF_SHA256, KeyType, Salt};
use chacha20poly1305::aead::{Aead, AeadCore, KeyInit, OsRng, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use secrecy::SecretString;
use sha2::{Digest, Sha256};
use zeroize::Zeroize;

use crate::gateway::error::{GatewayError, GatewayResult};

const NONCE_LEN: usize = 12;
const V2_MAGIC: &[u8; 4] = b"SGK2";
const V2_HKDF_SALT: &[u8] = b"superglue-gateway-proxy-secret";
const V2_HKDF_INFO: &[u8] = b"proxy-api-key-v2";
const V2_AAD_PREFIX: &[u8] = b"sgw:proxy:v2:";

struct KeyLen(usize);

impl KeyType for KeyLen {
    fn len(&self) -> usize {
        self.0
    }
}

/// Ciphertext and the nonce required to open it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedKey {
    pub nonce: Vec<u8>,
    pub ciphertext: Vec<u8>,
}

/// Encrypt `plaintext` for storage, bound to `slug` via AEAD associated data.
///
/// An empty master key, empty slug, or empty secret is rejected.
pub fn seal_api_key(master_key: &str, slug: &str, plaintext: &str) -> GatewayResult<SealedKey> {
    if master_key.is_empty() {
        return Err(GatewayError::bad_request(
            "master key is required to store a proxy API key",
        ));
    }
    if slug.is_empty() {
        return Err(GatewayError::bad_request(
            "provider slug is required to store a proxy API key",
        ));
    }
    if plaintext.is_empty() {
        return Err(GatewayError::bad_request("proxy API key is empty"));
    }
    let mut key_bytes = derive_v2_key(master_key)?;
    let cipher = ChaCha20Poly1305::new(Key::from_slice(&key_bytes));
    key_bytes.zeroize();

    let nonce = ChaCha20Poly1305::generate_nonce(&mut OsRng);
    let aad = v2_aad(slug);
    let body = cipher
        .encrypt(
            &nonce,
            Payload {
                msg: plaintext.as_bytes(),
                aad: &aad,
            },
        )
        .map_err(|_| GatewayError::Internal("failed to encrypt proxy API key".into()))?;

    let mut ciphertext = Vec::with_capacity(V2_MAGIC.len() + body.len());
    ciphertext.extend_from_slice(V2_MAGIC);
    ciphertext.extend_from_slice(&body);
    Ok(SealedKey {
        nonce: nonce.to_vec(),
        ciphertext,
    })
}

/// Decrypt a stored proxy API key. The error text does not include the secret.
pub fn open_api_key(
    master_key: &str,
    slug: &str,
    nonce: &[u8],
    ciphertext: &[u8],
) -> GatewayResult<SecretString> {
    if master_key.is_empty() {
        return Err(GatewayError::Internal(
            "master key is required to read a proxy API key".into(),
        ));
    }
    if nonce.len() != NONCE_LEN {
        return Err(GatewayError::Internal(
            "proxy API key nonce is invalid".into(),
        ));
    }
    let nonce = Nonce::from_slice(nonce);

    let plain = if let Some(body) = ciphertext.strip_prefix(V2_MAGIC) {
        if slug.is_empty() {
            return Err(GatewayError::Internal(
                "provider slug is required to read a proxy API key".into(),
            ));
        }
        let mut key_bytes = derive_v2_key(master_key)?;
        let cipher = ChaCha20Poly1305::new(Key::from_slice(&key_bytes));
        key_bytes.zeroize();

        let aad = v2_aad(slug);
        cipher
            .decrypt(
                nonce,
                Payload {
                    msg: body,
                    aad: &aad,
                },
            )
            .map_err(|_| GatewayError::Internal("failed to decrypt proxy API key".into()))?
    } else {
        let mut key_bytes: [u8; 32] = Sha256::digest(master_key.as_bytes()).into();
        let cipher = ChaCha20Poly1305::new(Key::from_slice(&key_bytes));
        key_bytes.zeroize();

        cipher
            .decrypt(nonce, ciphertext)
            .map_err(|_| GatewayError::Internal("failed to decrypt proxy API key".into()))?
    };

    let text = String::from_utf8(plain).map_err(|err| {
        let mut bytes = err.into_bytes();
        bytes.zeroize();
        GatewayError::Internal("proxy API key is not valid text".into())
    })?;
    Ok(SecretString::from(text))
}

/// Last four characters, prefixed when the secret is longer. Matches provider status.
#[must_use]
pub fn key_suffix(secret: &str) -> String {
    if secret.len() <= 4 {
        secret.to_string()
    } else {
        format!("...{}", &secret[secret.len() - 4..])
    }
}

static V2_KEY_CACHE: OnceLock<RwLock<HashMap<[u8; 32], [u8; 32]>>> = OnceLock::new();
const MAX_V2_KEY_CACHE: usize = 64;

fn derive_v2_key(master_key: &str) -> GatewayResult<[u8; 32]> {
    let master_hash: [u8; 32] = Sha256::digest(master_key.as_bytes()).into();
    let cache = V2_KEY_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(guard) = cache.read()
        && let Some(cached) = guard.get(&master_hash)
    {
        return Ok(*cached);
    }

    let salt = Salt::new(HKDF_SHA256, V2_HKDF_SALT);
    let prk = salt.extract(master_key.as_bytes());
    let okm = prk
        .expand(&[V2_HKDF_INFO], KeyLen(32))
        .map_err(|_| GatewayError::Internal("failed to derive proxy encryption key".into()))?;
    let mut key = [0u8; 32];
    okm.fill(&mut key)
        .map_err(|_| GatewayError::Internal("failed to expand proxy encryption key".into()))?;

    if let Ok(mut guard) = cache.write() {
        if guard.len() >= MAX_V2_KEY_CACHE {
            guard.clear();
        }
        guard.insert(master_hash, key);
    }
    Ok(key)
}

fn v2_aad(slug: &str) -> Vec<u8> {
    let mut aad = Vec::with_capacity(V2_AAD_PREFIX.len() + slug.len());
    aad.extend_from_slice(V2_AAD_PREFIX);
    aad.extend_from_slice(slug.as_bytes());
    aad
}

#[cfg(test)]
mod tests {
    use super::*;
    use secrecy::ExposeSecret;

    use crate::fixture::{Fixture as _, FixtureError as _};

    #[test]
    fn seal_round_trip_hides_the_plaintext() {
        let sealed = seal_api_key("master-secret", "local-vllm", "sk-proxy-token").or_fail();
        assert!(sealed.ciphertext.starts_with(V2_MAGIC));
        assert!(!sealed.ciphertext.windows(4).any(|w| w == b"sk-p"));
        let opened = open_api_key(
            "master-secret",
            "local-vllm",
            &sealed.nonce,
            &sealed.ciphertext,
        )
        .or_fail();
        assert_eq!(opened.expose_secret(), "sk-proxy-token");
    }

    #[test]
    fn wrong_master_key_does_not_open() {
        let sealed = seal_api_key("master-secret", "local-vllm", "sk-proxy-token").or_fail();
        let err = open_api_key(
            "other-secret",
            "local-vllm",
            &sealed.nonce,
            &sealed.ciphertext,
        )
        .err_or_fail();
        assert!(!err.to_string().contains("sk-proxy"));
    }

    #[test]
    fn cross_slug_relocation_fails_decryption() {
        let sealed = seal_api_key("master-secret", "trusted-upstream", "sk-proxy-token").or_fail();
        let err = open_api_key(
            "master-secret",
            "evil-upstream",
            &sealed.nonce,
            &sealed.ciphertext,
        )
        .err_or_fail();
        assert!(!err.to_string().contains("sk-proxy"));
    }

    #[test]
    fn legacy_v1_ciphertext_still_opens() {
        let digest = Sha256::digest(b"master-secret");
        let cipher = ChaCha20Poly1305::new(Key::from_slice(digest.as_slice()));
        let nonce = ChaCha20Poly1305::generate_nonce(&mut OsRng);
        let legacy_ct = cipher
            .encrypt(&nonce, b"sk-legacy-token".as_ref())
            .or_fail();

        let opened = open_api_key("master-secret", "any-slug", &nonce, &legacy_ct).or_fail();
        assert_eq!(opened.expose_secret(), "sk-legacy-token");
    }

    #[test]
    fn suffix_keeps_four_characters() {
        assert_eq!(key_suffix("abcd"), "abcd");
        assert_eq!(key_suffix("sk-proxy-token"), "...oken");
    }
}
