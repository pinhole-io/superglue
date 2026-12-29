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
