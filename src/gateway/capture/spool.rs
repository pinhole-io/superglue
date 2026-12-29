//! Local gzip NDJSON spool with size/age rotation and optional PQ envelope sealing.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use flate2::Compression;
use flate2::write::GzEncoder;
use tracing::{info, warn};
use zeroize::Zeroize;

use super::envelope::{CapturePublicKey, seal_envelope};
use super::record::CaptureRecord;

const SPOOL_SUFFIX: &str = ".ndjson.gz";
const SEALED_SUFFIX: &str = ".ndjson.gz.sgc1";
const SPOOL_PREFIX: &str = "gateway-";

#[derive(Debug)]
pub struct SpoolWriter {
    spool_dir: PathBuf,
    writer_id: String,
    rotate_bytes: u64,
    rotate_secs: u64,
    current_path: PathBuf,
    encoder: Option<GzEncoder<File>>,
    bytes_written: u64,
    opened_at: Instant,
    line_buf: Vec<u8>,
}

impl SpoolWriter {
    pub fn open(
        spool_dir: &Path,
        writer_id: &str,
        rotate_bytes: u64,
        rotate_secs: u64,
    ) -> io::Result<Self> {
        fs::create_dir_all(spool_dir)?;
        let (path, file) = Self::create_spool_file(spool_dir, writer_id)?;
        let encoder = GzEncoder::new(file, Compression::fast());
        Ok(Self {
            spool_dir: spool_dir.to_path_buf(),
            writer_id: writer_id.to_string(),
            rotate_bytes,
            rotate_secs,
            current_path: path,
            encoder: Some(encoder),
            bytes_written: 0,
            opened_at: Instant::now(),
            line_buf: Vec::with_capacity(4096),
        })
    }

    fn create_spool_file(spool_dir: &Path, writer_id: &str) -> io::Result<(PathBuf, File)> {
        let unique = uuid::Uuid::new_v4();
        let name = format!("{SPOOL_PREFIX}{writer_id}-{unique}{SPOOL_SUFFIX}");
        let path = spool_dir.join(name);
        let file = open_private_new_file(&path)?;
        Ok((path, file))
    }

    pub fn current_path(&self) -> &Path {
        &self.current_path
    }

    pub fn append(&mut self, record: &CaptureRecord) -> io::Result<()> {
        self.line_buf.clear();
        serde_json::to_writer(&mut self.line_buf, record)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        self.line_buf.push(b'\n');
        let encoder = self
            .encoder
            .as_mut()
            .ok_or_else(|| io::Error::other("spool encoder is closed"))?;
        encoder.write_all(&self.line_buf)?;
        self.bytes_written += self.line_buf.len() as u64;
        Ok(())
    }

    pub fn should_rotate(&self) -> bool {
        self.bytes_written >= self.rotate_bytes
            || self.opened_at.elapsed() >= Duration::from_secs(self.rotate_secs)
    }

    #[must_use]
    pub fn has_data(&self) -> bool {
        self.bytes_written > 0
    }

    /// Finish the current file and return its path for upload.
    pub fn rotate(&mut self) -> io::Result<PathBuf> {
        let rotated = self.current_path.clone();
        let encoder = self
            .encoder
            .take()
            .ok_or_else(|| io::Error::other("spool encoder is closed"))?;
        encoder
            .finish()
            .map_err(|e| io::Error::other(format!("gzip finish: {e}")))?;
        let (path, file) = Self::create_spool_file(&self.spool_dir, &self.writer_id)?;
        self.current_path = path;
        self.encoder = Some(GzEncoder::new(file, Compression::fast()));
        self.bytes_written = 0;
        self.opened_at = Instant::now();
        Ok(rotated)
    }

    /// List orphaned spool files from prior runs (`.ndjson.gz` and `.ndjson.gz.sgc1`).
    pub fn list_orphan_files(spool_dir: &Path) -> io::Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        if !spool_dir.is_dir() {
            return Ok(out);
        }
        for entry in fs::read_dir(spool_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file()
                && path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n.starts_with(SPOOL_PREFIX)
                        && (n.ends_with(SPOOL_SUFFIX) || n.ends_with(SEALED_SUFFIX))
                })
            {
                out.push(path);
            }
        }
        out.sort();
        Ok(out)
    }
}

/// Seal a rotated `.ndjson.gz` spool file atomically into `.ndjson.gz.sgc1` and delete the plaintext file.
pub fn seal_spool_file(path: &Path, public_key: &CapturePublicKey) -> io::Result<PathBuf> {
    let mut plaintext = fs::read(path)?;
    let sealed = seal_envelope(public_key, &plaintext).map_err(|e| {
        plaintext.zeroize();
        io::Error::other(e.to_string())
    })?;
    plaintext.zeroize();

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid spool file name"))?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let sealed_path = parent.join(format!("{file_name}.sgc1"));
    let tmp_path = parent.join(format!("{file_name}.sgc1.tmp"));

    if tmp_path.exists() {
        let _ = fs::remove_file(&tmp_path);
    }

    let write_res = (|| -> io::Result<()> {
        let mut file = open_private_new_file(&tmp_path)?;
        file.write_all(&sealed)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, &sealed_path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    fs::remove_file(path)?;
    Ok(sealed_path)
}

fn open_private_new_file(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

pub fn recover_orphan_spool_files(spool_dir: &Path) -> Vec<PathBuf> {
    match SpoolWriter::list_orphan_files(spool_dir) {
        Ok(files) => {
            if !files.is_empty() {
                info!(count = files.len(), "found orphaned capture spool files");
            }
            files
        }
        Err(err) => {
            warn!(%err, "failed to scan capture spool dir for orphans");
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::Fixture as _;
    use crate::gateway::capture::envelope::{CaptureKeyPair, open_envelope};
    use crate::gateway::capture::record::{CAPTURE_SCHEMA, CaptureApi, CaptureRecord};
    use serde_json::json;

    fn sample_record(id: &str) -> CaptureRecord {
        CaptureRecord {
            schema: CAPTURE_SCHEMA,
            request_id: id.into(),
            ts_start: "2026-01-01T00:00:00Z".into(),
            duration_ms: 1,
            user_id: "user".into(),
            key_id: None,
            api: CaptureApi::ChatCompletions,
            model_requested: "openai:gpt-4o".into(),
            model_resolved: None,
            stream: false,
            request: json!({}),
            response: None,
            sse: Vec::new(),
            sse_truncated: false,
            usage: None,
            cost_usd: None,
            error: None,
        }
    }

    #[test]
    fn rotates_when_byte_limit_exceeded() {
        let dir = tempfile::tempdir().or_fail();
        let mut writer =
            SpoolWriter::open(dir.path(), "test-writer", 64, 3600).or_fail_with("open spool");
        let big = "x".repeat(128);
        let mut record = sample_record("big");
        record.request = json!({ "payload": big });
        writer.append(&record).or_fail();
        assert!(writer.should_rotate());
        let rotated = writer.rotate().or_fail();
        assert!(rotated.exists());
        assert_ne!(rotated, writer.current_path());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&rotated).or_fail().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn seal_spool_file_replaces_plaintext_with_sgc1() {
        let dir = tempfile::tempdir().or_fail();
        let kp = CaptureKeyPair::generate().or_fail();
        let mut writer =
            SpoolWriter::open(dir.path(), "test-writer", 64, 3600).or_fail_with("open spool");
        writer.append(&sample_record("rec-1")).or_fail();
        let rotated = writer.rotate().or_fail();
        let raw_gz = fs::read(&rotated).or_fail();

        let sealed = seal_spool_file(&rotated, &kp.public_key).or_fail();
        assert!(!rotated.exists());
        assert!(sealed.exists());
        assert!(sealed.to_string_lossy().ends_with(".ndjson.gz.sgc1"));

        let sealed_bytes = fs::read(&sealed).or_fail();
        let decrypted = open_envelope(&kp.private_key, &sealed_bytes).or_fail();
        assert_eq!(decrypted, raw_gz);
    }

    #[test]
    fn lists_orphan_files() {
        let dir = tempfile::tempdir().or_fail();
        let plain = dir.path().join("gateway-dead-beef-1.ndjson.gz");
        let sealed = dir.path().join("gateway-dead-beef-2.ndjson.gz.sgc1");
        File::create(&plain).or_fail();
        File::create(&sealed).or_fail();
        let orphans = SpoolWriter::list_orphan_files(dir.path()).or_fail();
        assert_eq!(orphans, vec![plain, sealed]);
    }
}
