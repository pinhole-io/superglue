//! Hybrid post-quantum envelope encryption (`ML-KEM-768` + `X25519` + `ChaCha20Poly1305`)
//! for LLM traffic capture spools and S3 archives.

use std::fmt;
use std::str::FromStr;

use aws_lc_rs::agreement::{
    EphemeralPrivateKey, PrivateKey, UnparsedPublicKey, X25519, agree, agree_ephemeral,
};
use aws_lc_rs::encoding::{AsBigEndian, Curve25519SeedBin};
use aws_lc_rs::hkdf::{HKDF_SHA256, KeyType, Salt};
use aws_lc_rs::kem::{Ciphertext, DecapsulationKey, EncapsulationKey, ML_KEM_768};
use aws_lc_rs::rand::SystemRandom;
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use chacha20poly1305::aead::{Aead, AeadCore, KeyInit, OsRng, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use secrecy::{ExposeSecret, SecretBox, SecretString};
use thiserror::Error;
use zeroize::Zeroize;

const PUB_BUNDLE_MAGIC: &[u8; 5] = b"SGPK1";
const SEC_BUNDLE_MAGIC: &[u8; 5] = b"SGSK1";
const ENVELOPE_MAGIC: &[u8; 4] = b"SGC1";
const PUB_STRING_PREFIX: &str = "SGPK1:";
const SEC_STRING_PREFIX: &str = "SGSK1:";

const MLKEM768_EK_LEN: usize = 1184;
const MLKEM768_DK_LEN: usize = 2400;
const MLKEM768_CT_LEN: usize = 1088;
const X25519_KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;
const TAG_LEN: usize = 16;
const AEAD_KEY_LEN: usize = 32;
const SHARED_SECRET_LEN: usize = 32;

const PUB_PAYLOAD_LEN: usize = MLKEM768_EK_LEN + X25519_KEY_LEN;
const SEC_PAYLOAD_LEN: usize = MLKEM768_DK_LEN + X25519_KEY_LEN;
const PUB_BUNDLE_LEN: usize = PUB_BUNDLE_MAGIC.len() + PUB_PAYLOAD_LEN;
const SEC_BUNDLE_LEN: usize = SEC_BUNDLE_MAGIC.len() + SEC_PAYLOAD_LEN;

const HEADER_LEN: usize = ENVELOPE_MAGIC.len() + MLKEM768_CT_LEN + X25519_KEY_LEN + NONCE_LEN;
const MIN_ENVELOPE_BYTES: usize = HEADER_LEN + TAG_LEN;

/// Upper bound on encrypted capture objects to guard against unbounded allocation.
pub const MAX_ENVELOPE_BYTES: usize = 256 * 1024 * 1024;

const HKDF_INFO_PREFIX: &[u8] = b"superglue-capture-v1";

struct KeyLen(usize);

impl KeyType for KeyLen {
    fn len(&self) -> usize {
        self.0
    }
}

/// Errors returned by capture envelope key parsing, sealing, or opening.
///
/// Messages are safe to surface in logs and admin responses without leaking key
/// material or plaintext content.
#[derive(Debug, Error)]
pub enum EnvelopeError {
    #[error("capture key encoding is invalid")]
    InvalidKey,
    #[error("capture envelope is invalid or corrupted")]
    InvalidEnvelope,
    #[error("capture envelope exceeds maximum supported size")]
    EnvelopeTooLarge,
    #[error("capture cryptographic operation failed")]
    Crypto,
}

/// Public key bundle (`SGPK1 || mlkem768_ek || x25519_pub`) for sealing capture files.
#[derive(Clone, PartialEq, Eq)]
pub struct CapturePublicKey {
    mlkem_ek: [u8; MLKEM768_EK_LEN],
    x25519_pub: [u8; X25519_KEY_LEN],
}

impl fmt::Debug for CapturePublicKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CapturePublicKey")
            .field("mlkem_ek_len", &MLKEM768_EK_LEN)
            .field("x25519_pub_len", &X25519_KEY_LEN)
            .finish()
    }
}

impl CapturePublicKey {
    /// Serialize into the raw binary bundle (`SGPK1 || mlkem768_ek || x25519_pub`).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(PUB_BUNDLE_LEN);
        out.extend_from_slice(PUB_BUNDLE_MAGIC);
        out.extend_from_slice(&self.mlkem_ek);
        out.extend_from_slice(&self.x25519_pub);
        out
    }

    /// Parse a raw binary bundle (`SGPK1 || mlkem768_ek || x25519_pub`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, EnvelopeError> {
        if bytes.len() != PUB_BUNDLE_LEN || !bytes.starts_with(PUB_BUNDLE_MAGIC) {
            return Err(EnvelopeError::InvalidKey);
        }
        Self::from_payload(&bytes[PUB_BUNDLE_MAGIC.len()..])
    }

    fn from_payload(payload: &[u8]) -> Result<Self, EnvelopeError> {
        if payload.len() != PUB_PAYLOAD_LEN {
            return Err(EnvelopeError::InvalidKey);
        }
        let mlkem_slice = &payload[..MLKEM768_EK_LEN];
        let x25519_slice = &payload[MLKEM768_EK_LEN..];
        EncapsulationKey::new(&ML_KEM_768, mlkem_slice).map_err(|_| EnvelopeError::InvalidKey)?;
        let mut mlkem_ek = [0u8; MLKEM768_EK_LEN];
        mlkem_ek.copy_from_slice(mlkem_slice);
        let mut x25519_pub = [0u8; X25519_KEY_LEN];
        x25519_pub.copy_from_slice(x25519_slice);
        Ok(Self {
            mlkem_ek,
            x25519_pub,
        })
    }

    /// Encode as a printable `SGPK1:...` token suitable for env vars and CLI output.
    #[must_use]
    pub fn encode(&self) -> String {
        let mut payload = Vec::with_capacity(PUB_PAYLOAD_LEN);
        payload.extend_from_slice(&self.mlkem_ek);
        payload.extend_from_slice(&self.x25519_pub);
        format!("{PUB_STRING_PREFIX}{}", URL_SAFE_NO_PAD.encode(&payload))
    }
}

impl FromStr for CapturePublicKey {
    type Err = EnvelopeError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        if let Some(encoded) = trimmed.strip_prefix(PUB_STRING_PREFIX) {
            let payload = decode_base64(encoded)?;
            return Self::from_payload(&payload);
        }
        let bundle = decode_base64(trimmed)?;
        Self::from_bytes(&bundle)
    }
}

/// Private key bundle (`SGSK1 || mlkem768_dk || x25519_priv`) wrapped in `SecretBox`.
#[derive(Clone)]
pub struct CapturePrivateKey {
    bundle: SecretBox<[u8]>,
}

impl fmt::Debug for CapturePrivateKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CapturePrivateKey").finish_non_exhaustive()
    }
}

impl CapturePrivateKey {
    /// Parse a raw binary bundle (`SGSK1 || mlkem768_dk || x25519_priv`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, EnvelopeError> {
        if bytes.len() != SEC_BUNDLE_LEN || !bytes.starts_with(SEC_BUNDLE_MAGIC) {
            return Err(EnvelopeError::InvalidKey);
        }
        Self::from_payload(&bytes[SEC_BUNDLE_MAGIC.len()..])
    }

    fn from_payload(payload: &[u8]) -> Result<Self, EnvelopeError> {
        if payload.len() != SEC_PAYLOAD_LEN {
            return Err(EnvelopeError::InvalidKey);
        }
        let dk_slice = &payload[..MLKEM768_DK_LEN];
        let x25519_slice = &payload[MLKEM768_DK_LEN..];
        DecapsulationKey::new(&ML_KEM_768, dk_slice).map_err(|_| EnvelopeError::InvalidKey)?;
        PrivateKey::from_private_key(&X25519, x25519_slice)
            .map_err(|_| EnvelopeError::InvalidKey)?;

        let mut raw = Vec::with_capacity(SEC_BUNDLE_LEN);
        raw.extend_from_slice(SEC_BUNDLE_MAGIC);
        raw.extend_from_slice(payload);
        Ok(Self {
            bundle: SecretBox::new(raw.into_boxed_slice()),
        })
    }

    /// Encode as a `SecretString` (`SGSK1:...`) for operator export.
    #[must_use]
    pub fn encode(&self) -> SecretString {
        let payload = &self.bundle.expose_secret()[SEC_BUNDLE_MAGIC.len()..];
        let mut encoded = URL_SAFE_NO_PAD.encode(payload);
        let mut full = String::with_capacity(SEC_STRING_PREFIX.len() + encoded.len());
        full.push_str(SEC_STRING_PREFIX);
        full.push_str(&encoded);
        encoded.zeroize();
        SecretString::from(full)
    }

    /// Access the raw binary bundle (`SGSK1 || mlkem768_dk || x25519_priv`).
    #[must_use]
    pub fn expose_bytes(&self) -> &[u8] {
        self.bundle.expose_secret()
    }

    fn mlkem_dk(&self) -> Result<DecapsulationKey, EnvelopeError> {
        let dk_slice = &self.bundle.expose_secret()
            [SEC_BUNDLE_MAGIC.len()..SEC_BUNDLE_MAGIC.len() + MLKEM768_DK_LEN];
        DecapsulationKey::new(&ML_KEM_768, dk_slice).map_err(|_| EnvelopeError::InvalidKey)
    }

    fn x25519_priv(&self) -> Result<PrivateKey, EnvelopeError> {
        let start = SEC_BUNDLE_MAGIC.len() + MLKEM768_DK_LEN;
        PrivateKey::from_private_key(&X25519, &self.bundle.expose_secret()[start..])
            .map_err(|_| EnvelopeError::InvalidKey)
    }
}

impl FromStr for CapturePrivateKey {
    type Err = EnvelopeError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        if let Some(encoded) = trimmed.strip_prefix(SEC_STRING_PREFIX) {
            let mut payload = decode_base64(encoded)?;
            let res = Self::from_payload(&payload);
            payload.zeroize();
            return res;
        }
        let mut bundle = decode_base64(trimmed)?;
        let res = Self::from_bytes(&bundle);
        bundle.zeroize();
        res
    }
}

/// Freshly generated hybrid capture keypair.
#[derive(Debug)]
pub struct CaptureKeyPair {
    pub public_key: CapturePublicKey,
    pub private_key: CapturePrivateKey,
}

impl CaptureKeyPair {
    /// Generate a fresh `ML-KEM-768` + `X25519` capture keypair.
    pub fn generate() -> Result<Self, EnvelopeError> {
        let mlkem_dk =
            DecapsulationKey::generate(&ML_KEM_768).map_err(|_| EnvelopeError::Crypto)?;
        let mlkem_ek = mlkem_dk
            .encapsulation_key()
            .map_err(|_| EnvelopeError::Crypto)?;
        let mlkem_ek_bytes = mlkem_ek.key_bytes().map_err(|_| EnvelopeError::Crypto)?;
        let mlkem_dk_bytes = mlkem_dk.key_bytes().map_err(|_| EnvelopeError::Crypto)?;

        let x25519_priv = PrivateKey::generate(&X25519).map_err(|_| EnvelopeError::Crypto)?;
        let x25519_pub = x25519_priv
            .compute_public_key()
            .map_err(|_| EnvelopeError::Crypto)?;
        let x25519_seed: Curve25519SeedBin<'static> = x25519_priv
            .as_be_bytes()
            .map_err(|_| EnvelopeError::Crypto)?;

        let mut ek_arr = [0u8; MLKEM768_EK_LEN];
        if mlkem_ek_bytes.as_ref().len() != MLKEM768_EK_LEN {
            return Err(EnvelopeError::Crypto);
        }
        ek_arr.copy_from_slice(mlkem_ek_bytes.as_ref());

        let mut x_pub_arr = [0u8; X25519_KEY_LEN];
        if x25519_pub.as_ref().len() != X25519_KEY_LEN {
            return Err(EnvelopeError::Crypto);
        }
        x_pub_arr.copy_from_slice(x25519_pub.as_ref());

        if mlkem_dk_bytes.as_ref().len() != MLKEM768_DK_LEN
            || x25519_seed.as_ref().len() != X25519_KEY_LEN
        {
            return Err(EnvelopeError::Crypto);
        }

        let mut sec_bundle = Vec::with_capacity(SEC_BUNDLE_LEN);
        sec_bundle.extend_from_slice(SEC_BUNDLE_MAGIC);
        sec_bundle.extend_from_slice(mlkem_dk_bytes.as_ref());
        sec_bundle.extend_from_slice(x25519_seed.as_ref());

        Ok(Self {
            public_key: CapturePublicKey {
                mlkem_ek: ek_arr,
                x25519_pub: x_pub_arr,
            },
            private_key: CapturePrivateKey {
                bundle: SecretBox::new(sec_bundle.into_boxed_slice()),
            },
        })
    }
}

/// Seal `plaintext` into a hybrid `SGC1` envelope for `recipient`.
pub fn seal_envelope(
    recipient: &CapturePublicKey,
    plaintext: &[u8],
) -> Result<Vec<u8>, EnvelopeError> {
    if plaintext.len().saturating_add(HEADER_LEN + TAG_LEN) > MAX_ENVELOPE_BYTES {
        return Err(EnvelopeError::EnvelopeTooLarge);
    }

    let ek = EncapsulationKey::new(&ML_KEM_768, &recipient.mlkem_ek)
        .map_err(|_| EnvelopeError::InvalidKey)?;
    let (kem_ct, ss_mlkem) = ek.encapsulate().map_err(|_| EnvelopeError::Crypto)?;

    let rng = SystemRandom::new();
    let eph_priv =
        EphemeralPrivateKey::generate(&X25519, &rng).map_err(|_| EnvelopeError::Crypto)?;
    let eph_pub = eph_priv
        .compute_public_key()
        .map_err(|_| EnvelopeError::Crypto)?;

    let nonce = ChaCha20Poly1305::generate_nonce(&mut OsRng);

    let mut header = Vec::with_capacity(HEADER_LEN);
    header.extend_from_slice(ENVELOPE_MAGIC);
    header.extend_from_slice(kem_ct.as_ref());
    header.extend_from_slice(eph_pub.as_ref());
    header.extend_from_slice(nonce.as_slice());

    let mut aead_key = agree_ephemeral(
        eph_priv,
        UnparsedPublicKey::new(&X25519, &recipient.x25519_pub),
        EnvelopeError::Crypto,
        |ss_x25519| {
            derive_aead_key(
                ss_mlkem.as_ref(),
                ss_x25519,
                kem_ct.as_ref(),
                eph_pub.as_ref(),
                &recipient.x25519_pub,
            )
        },
    )?;

    let cipher = ChaCha20Poly1305::new(Key::from_slice(&aead_key));
    aead_key.zeroize();

    let ciphertext = cipher
        .encrypt(
            &nonce,
            Payload {
                msg: plaintext,
                aad: &header,
            },
        )
        .map_err(|_| EnvelopeError::Crypto)?;

    let mut out = Vec::with_capacity(header.len() + ciphertext.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Open an `SGC1` envelope using `private_key`, validating header bounds and tag.
pub fn open_envelope(
    private_key: &CapturePrivateKey,
    blob: &[u8],
) -> Result<Vec<u8>, EnvelopeError> {
    if blob.len() > MAX_ENVELOPE_BYTES {
        return Err(EnvelopeError::EnvelopeTooLarge);
    }
    if blob.len() < MIN_ENVELOPE_BYTES || !blob.starts_with(ENVELOPE_MAGIC) {
        return Err(EnvelopeError::InvalidEnvelope);
    }

    let header = &blob[..HEADER_LEN];
    let kem_ct_start = ENVELOPE_MAGIC.len();
    let eph_pub_start = kem_ct_start + MLKEM768_CT_LEN;
    let nonce_start = eph_pub_start + X25519_KEY_LEN;

    let kem_ct = &blob[kem_ct_start..eph_pub_start];
    let eph_pub = &blob[eph_pub_start..nonce_start];
    let nonce = Nonce::from_slice(&blob[nonce_start..HEADER_LEN]);
    let ciphertext = &blob[HEADER_LEN..];

    let mlkem_dk = private_key.mlkem_dk()?;
    let ss_mlkem = mlkem_dk
        .decapsulate(Ciphertext::from(kem_ct))
        .map_err(|_| EnvelopeError::Crypto)?;

    let x25519_priv = private_key.x25519_priv()?;
    let recipient_x25519_pub = x25519_priv
        .compute_public_key()
        .map_err(|_| EnvelopeError::Crypto)?;

    let mut aead_key = agree(
        &x25519_priv,
        UnparsedPublicKey::new(&X25519, eph_pub),
        EnvelopeError::Crypto,
        |ss_x25519| {
            derive_aead_key(
                ss_mlkem.as_ref(),
                ss_x25519,
                kem_ct,
                eph_pub,
                recipient_x25519_pub.as_ref(),
            )
        },
    )?;

    let cipher = ChaCha20Poly1305::new(Key::from_slice(&aead_key));
    aead_key.zeroize();

    cipher
        .decrypt(
            nonce,
            Payload {
                msg: ciphertext,
                aad: header,
            },
        )
        .map_err(|_| EnvelopeError::InvalidEnvelope)
}

fn derive_aead_key(
    ss_mlkem: &[u8],
    ss_x25519: &[u8],
    kem_ct: &[u8],
    eph_pub: &[u8],
    recipient_x25519_pub: &[u8],
) -> Result<[u8; AEAD_KEY_LEN], EnvelopeError> {
    if ss_mlkem.len() != SHARED_SECRET_LEN || ss_x25519.len() != SHARED_SECRET_LEN {
        return Err(EnvelopeError::Crypto);
    }
    let mut ikm = [0u8; SHARED_SECRET_LEN * 2];
    ikm[..SHARED_SECRET_LEN].copy_from_slice(ss_mlkem);
    ikm[SHARED_SECRET_LEN..].copy_from_slice(ss_x25519);

    let salt = Salt::none(HKDF_SHA256);
    let prk = salt.extract(&ikm);
    ikm.zeroize();

    let info = [HKDF_INFO_PREFIX, kem_ct, eph_pub, recipient_x25519_pub];
    let okm = prk
        .expand(&info, KeyLen(AEAD_KEY_LEN))
        .map_err(|_| EnvelopeError::Crypto)?;
    let mut out = [0u8; AEAD_KEY_LEN];
    okm.fill(&mut out).map_err(|_| EnvelopeError::Crypto)?;
    Ok(out)
}

fn decode_base64(raw: &str) -> Result<Vec<u8>, EnvelopeError> {
    URL_SAFE_NO_PAD
        .decode(raw)
        .or_else(|_| STANDARD.decode(raw))
        .map_err(|_| EnvelopeError::InvalidKey)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::fixture::Fixture as _;

    #[test]
    fn keygen_and_envelope_round_trip() {
        let kp = CaptureKeyPair::generate().or_fail();
        let pub_str = kp.public_key.encode();
        let sec_str = kp.private_key.encode();
        assert!(pub_str.starts_with("SGPK1:"));
        assert!(sec_str.expose_secret().starts_with("SGSK1:"));
        assert!(kp.public_key.to_bytes().starts_with(b"SGPK1"));
        assert!(kp.private_key.expose_bytes().starts_with(b"SGSK1"));

        let parsed_pub = CapturePublicKey::from_str(&pub_str).or_fail();
        let parsed_sec = CapturePrivateKey::from_str(sec_str.expose_secret()).or_fail();

        let plaintext = b"{\"request_id\":\"req-1\",\"secret\":\"hello world\"}\n";
        let sealed = seal_envelope(&parsed_pub, plaintext).or_fail();
        assert!(sealed.starts_with(b"SGC1"));
        assert!(!sealed.windows(5).any(|w| w == b"hello"));

        let opened = open_envelope(&parsed_sec, &sealed).or_fail();
        assert_eq!(opened, plaintext);
    }

    #[test]
    fn key_string_accepts_full_bundle_base64() {
        let kp = CaptureKeyPair::generate().or_fail();
        let raw_pub_b64 = STANDARD.encode(kp.public_key.to_bytes());
        let raw_sec_b64 = STANDARD.encode(kp.private_key.expose_bytes());

        let parsed_pub = CapturePublicKey::from_str(&raw_pub_b64).or_fail();
        let parsed_sec = CapturePrivateKey::from_str(&raw_sec_b64).or_fail();

        let sealed = seal_envelope(&parsed_pub, b"payload").or_fail();
        let opened = open_envelope(&parsed_sec, &sealed).or_fail();
        assert_eq!(opened, b"payload");
    }

    #[test]
    fn tampered_header_and_ciphertext_are_rejected() {
        let kp = CaptureKeyPair::generate().or_fail();
        let mut sealed = seal_envelope(&kp.public_key, b"capture-data").or_fail();

        // Tamper with KEM ciphertext inside header (AAD-protected).
        let mut bad_kem = sealed.clone();
        bad_kem[10] ^= 0xff;
        assert!(open_envelope(&kp.private_key, &bad_kem).is_err());

        // Tamper with ephemeral X25519 key.
        let mut bad_eph = sealed.clone();
        bad_eph[4 + MLKEM768_CT_LEN + 1] ^= 0xff;
        assert!(open_envelope(&kp.private_key, &bad_eph).is_err());

        // Tamper with ciphertext body.
        let last = sealed.len() - 1;
        sealed[last] ^= 0x01;
        assert!(open_envelope(&kp.private_key, &sealed).is_err());
    }

    #[test]
    fn wrong_private_key_and_truncated_blob_fail() {
        let kp1 = CaptureKeyPair::generate().or_fail();
        let kp2 = CaptureKeyPair::generate().or_fail();
        let sealed = seal_envelope(&kp1.public_key, b"sensitive").or_fail();

        assert!(open_envelope(&kp2.private_key, &sealed).is_err());
        assert!(open_envelope(&kp1.private_key, &sealed[..HEADER_LEN]).is_err());
        assert!(open_envelope(&kp1.private_key, b"SGC1short").is_err());
    }
}
