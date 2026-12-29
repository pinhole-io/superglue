//! Offline file transcription.
//!
//! OpenAI and Groq use `/v1/audio/transcriptions`.
//! xAI uses `/v1/stt`.

use std::str::FromStr;

use secrecy::ExposeSecret;
use serde::Deserialize;
use thiserror::Error;

use crate::http::{Error as HttpError, HttpClient, join_base_url};
use crate::providers::{
    ProviderCredentials, ProviderId, parse_model_ref, rate_limit_key_for, wire_model_id,
};

const DEFAULT_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Word-level timing from a verbose transcription response.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptWord {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Full-file transcription plus optional word timestamps.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    pub text: String,
    pub words: Vec<TranscriptWord>,
}

#[derive(Debug, Error)]
pub enum TranscribeError {
    #[error(transparent)]
    Http(#[from] HttpError),
    #[error(transparent)]
    Credentials(#[from] crate::providers::CredentialsError),
    #[error("unsupported provider for file transcription: {0}")]
    UnsupportedProvider(ProviderId),
    #[error("file transcription provider is unsupported")]
    UnsupportedProviderName,
    #[error("audio filename is invalid")]
    BadFilename,
    #[error("audio too large: {bytes} bytes (max {max})")]
    FileTooLarge { bytes: usize, max: usize },
    #[error(transparent)]
    Serde(#[from] serde_json::Error),
}

/// Providers that expose file transcription.
#[must_use]
pub fn supports_transcription(provider: ProviderId) -> bool {
    matches!(
        provider,
        ProviderId::OpenAi | ProviderId::Groq | ProviderId::Xai
    )
}

/// Pick a file-STT provider from credentials.
///
/// Uses `preferred` when it supports transcription and has a key.
/// Otherwise uses OpenAI, then Groq.
#[must_use]
pub fn transcription_provider(
    preferred: ProviderId,
    credentials: &ProviderCredentials,
) -> Option<ProviderId> {
    if supports_transcription(preferred) && credentials.has_key(preferred) {
        return Some(preferred);
    }
    [ProviderId::OpenAi, ProviderId::Groq]
        .into_iter()
        .find(|provider| credentials.has_key(*provider))
}

/// Upstream path for a provider's own transcription API.
///
/// OpenAI and Groq use `/v1/audio/transcriptions`. xAI uses `/v1/stt`.
#[must_use]
pub fn provider_transcription_path(provider: ProviderId) -> &'static str {
    match provider {
        ProviderId::Xai => "/v1/stt",
        _ => "/v1/audio/transcriptions",
    }
}

/// Path for file transcription from this process.
///
/// The provider default base URL uses [`provider_transcription_path`].
/// Any other base URL uses `/v1/speech/transcriptions`, so a hop through this
/// gateway does not call the provider path on itself.
#[must_use]
pub fn transcriptions_path(base_url: &str, provider: ProviderId) -> &'static str {
    if base_url == provider.default_base_url() {
        provider_transcription_path(provider)
    } else {
        "/v1/speech/transcriptions"
    }
}

/// Default STT model for a provider that supports file transcription.
#[must_use]
pub fn default_transcription_model(provider: ProviderId) -> Option<&'static str> {
    match provider {
        ProviderId::OpenAi => Some("whisper-1"),
        ProviderId::Groq => Some("whisper-large-v3"),
        ProviderId::Xai => Some("grok-voice-transcribe-2.0"),
        _ => None,
    }
}

/// Reject a filename that is empty, too long, or contains a path or a control character.
///
/// The transcription call sends this name as a multipart field.
pub fn check_audio_filename(filename: &str) -> Result<(), TranscribeError> {
    if filename.is_empty()
        || filename.len() > 255
        || filename.contains(['/', '\\'])
        || filename.chars().any(char::is_control)
    {
        return Err(TranscribeError::BadFilename);
    }
    Ok(())
}

/// Resolve a transcription provider name. An unknown name does not echo the input.
pub fn transcription_provider_from_name(name: &str) -> Result<ProviderId, TranscribeError> {
    let provider =
        ProviderId::from_str(name).map_err(|_| TranscribeError::UnsupportedProviderName)?;
    if supports_transcription(provider) {
        Ok(provider)
    } else {
        Err(TranscribeError::UnsupportedProvider(provider))
    }
}

/// Transcribe audio and return JSON for a language binding.
///
/// The object is `{provider, model, text, words}`. Do not log `bytes` or `text`.
pub async fn transcribe_json(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    provider_name: &str,
    filename: &str,
    bytes: Vec<u8>,
) -> Result<String, TranscribeError> {
    Ok(
        transcribe_value(http, credentials, provider_name, filename, bytes)
            .await?
            .to_string(),
    )
}

/// Transcribe audio and return a structured JSON value for language bindings.
pub async fn transcribe_value(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    provider_name: &str,
    filename: &str,
    bytes: Vec<u8>,
) -> Result<serde_json::Value, TranscribeError> {
    check_audio_filename(filename)?;
    let provider = transcription_provider_from_name(provider_name)?;
    let transcript = transcribe(http, credentials, provider, filename, bytes).await?;
    let words: Vec<serde_json::Value> = transcript
        .words
        .iter()
        .map(|word| {
            serde_json::json!({
                "start": word.start,
                "end": word.end,
                "text": word.text,
            })
        })
        .collect();
    Ok(serde_json::json!({
        "provider": provider.as_str(),
        "model": default_transcription_model(provider).unwrap_or(""),
        "text": transcript.text,
        "words": words,
    }))
}

/// Transcribe audio bytes with word timestamps when the provider returns them.
///
/// Do not log `bytes` or the resulting transcript text.
pub async fn transcribe(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    provider: ProviderId,
    filename: &str,
    bytes: Vec<u8>,
) -> Result<Transcript, TranscribeError> {
    let model = default_transcription_model(provider)
        .ok_or(TranscribeError::UnsupportedProvider(provider))?;
    if bytes.len() > DEFAULT_MAX_BYTES {
        return Err(TranscribeError::FileTooLarge {
            bytes: bytes.len(),
            max: DEFAULT_MAX_BYTES,
        });
    }

    let model_ref = parse_model_ref(&format!("{}:{model}", provider.as_str()));
    let key = credentials.key_for(provider)?;
    let base_url = credentials.base_url_for(provider);
    let url = join_base_url(&base_url, transcriptions_path(&base_url, provider));
    let rate_limit_key = rate_limit_key_for(&model_ref, credentials)?;
    let auth = format!("Bearer {}", key.expose_secret());
    let wire_model = wire_model_id(&model_ref, &base_url, provider);
    let fields: Vec<(&str, &str)> = if provider == ProviderId::Xai {
        vec![("model", wire_model.as_str())]
    } else {
        vec![
            ("model", wire_model.as_str()),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
        ]
    };

    let value = http
        .post_multipart_with_fields(crate::http::MultipartUpload {
            url: &url,
            headers: &[("Authorization", auth.as_str())],
            fields: &fields,
            filename,
            file_bytes: bytes.into(),
            mime: mime_from_filename(filename),
            rate_limit_key: Some(rate_limit_key),
        })
        .await?;
    parse_verbose_transcript(value)
}

fn mime_from_filename(filename: &str) -> &'static str {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".wav") {
        "audio/wav"
    } else if lower.ends_with(".mp3") {
        "audio/mpeg"
    } else {
        "application/octet-stream"
    }
}

#[derive(Debug, Deserialize)]
struct VerboseTranscriptResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    words: Vec<VerboseWord>,
    #[serde(default)]
    segments: Vec<VerboseSegment>,
}

#[derive(Debug, Clone, Deserialize)]
struct VerboseWord {
    #[serde(default)]
    word: String,
    /// xAI names the token `text`. OpenAI names it `word`.
    #[serde(default)]
    text: String,
    #[serde(default)]
    start: f64,
    #[serde(default)]
    end: f64,
}

#[derive(Debug, Deserialize)]
struct VerboseSegment {
    #[serde(default)]
    text: String,
    #[serde(default)]
    start: f64,
    #[serde(default)]
    end: f64,
    #[serde(default)]
    words: Vec<VerboseWord>,
}

fn parse_verbose_transcript(value: serde_json::Value) -> Result<Transcript, TranscribeError> {
    let parsed: VerboseTranscriptResponse = serde_json::from_value(value)?;
    let mut words: Vec<TranscriptWord> = parsed
        .words
        .into_iter()
        .filter_map(word_from_verbose)
        .collect();
    if words.is_empty() {
        words = parsed
            .segments
            .iter()
            .flat_map(|segment| {
                if segment.words.is_empty() {
                    word_from_verbose(VerboseWord {
                        word: segment.text.clone(),
                        text: String::new(),
                        start: segment.start,
                        end: segment.end,
                    })
                    .into_iter()
                    .collect::<Vec<_>>()
                } else {
                    segment
                        .words
                        .iter()
                        .cloned()
                        .filter_map(word_from_verbose)
                        .collect()
                }
            })
            .collect();
    }
    Ok(Transcript {
        text: parsed.text,
        words,
    })
}

fn word_from_verbose(word: VerboseWord) -> Option<TranscriptWord> {
    let text = if word.word.trim().is_empty() {
        word.text.trim()
    } else {
        word.word.trim()
    };
    if text.is_empty() {
        return None;
    }
    Some(TranscriptWord {
        start: word.start,
        end: word.end,
        text: text.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::{check_audio_filename, parse_verbose_transcript, supports_transcription};

    use crate::fixture::Fixture as _;

    #[test]
    fn rejects_a_path_filename() {
        assert!(check_audio_filename("sample.mp3").is_ok());
        assert!(check_audio_filename("../sample.mp3").is_err());
        assert!(check_audio_filename("a/b.mp3").is_err());
        assert!(check_audio_filename("").is_err());
    }
    use crate::providers::ProviderId;
    use serde_json::json;

    #[test]
    fn openai_groq_and_xai_support_transcription() {
        assert!(supports_transcription(ProviderId::OpenAi));
        assert!(supports_transcription(ProviderId::Groq));
        assert!(supports_transcription(ProviderId::Xai));
        assert!(!supports_transcription(ProviderId::Anthropic));
    }

    #[test]
    fn transcriptions_path_uses_speech_on_gateway_base_url() {
        use super::transcriptions_path;

        assert_eq!(
            transcriptions_path(ProviderId::OpenAi.default_base_url(), ProviderId::OpenAi),
            "/v1/audio/transcriptions"
        );
        assert_eq!(
            transcriptions_path("https://gateway.myharn.sh", ProviderId::OpenAi),
            "/v1/speech/transcriptions"
        );
        assert_eq!(
            transcriptions_path(ProviderId::Xai.default_base_url(), ProviderId::Xai),
            "/v1/stt"
        );
        assert_eq!(
            transcriptions_path("https://gateway.myharn.sh", ProviderId::Xai),
            "/v1/speech/transcriptions"
        );
    }

    #[test]
    fn xai_is_not_a_transcription_fallback() {
        use super::transcription_provider;
        use crate::providers::ProviderCredentials;

        let mut only_xai = ProviderCredentials::new();
        only_xai.insert_key(ProviderId::Xai, "xai-key");
        assert_eq!(
            transcription_provider(ProviderId::Xai, &only_xai),
            Some(ProviderId::Xai)
        );
        assert_eq!(
            transcription_provider(ProviderId::OpenRouter, &only_xai),
            None
        );
    }

    #[test]
    fn transcription_provider_prefers_chat_provider_then_openai() {
        use super::transcription_provider;
        use crate::providers::ProviderCredentials;

        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-openai");
        creds.insert_key(ProviderId::Groq, "gsk-groq");
        assert_eq!(
            transcription_provider(ProviderId::Groq, &creds),
            Some(ProviderId::Groq)
        );
        assert_eq!(
            transcription_provider(ProviderId::OpenRouter, &creds),
            Some(ProviderId::OpenAi)
        );

        let empty = ProviderCredentials::new();
        assert_eq!(transcription_provider(ProviderId::OpenAi, &empty), None);
    }

    #[test]
    fn parse_prefers_top_level_words() {
        let transcript = parse_verbose_transcript(json!({
            "text": "hello world",
            "words": [
                {"word": "hello", "start": 0.0, "end": 0.4},
                {"word": "world", "start": 0.5, "end": 0.9}
            ]
        }))
        .or_fail_with("parse");
        assert_eq!(transcript.text, "hello world");
        assert_eq!(transcript.words.len(), 2);
        assert_eq!(transcript.words[0].text, "hello");
    }

    #[test]
    fn parse_falls_back_to_segment_words() {
        let transcript = parse_verbose_transcript(json!({
            "text": "hi",
            "segments": [{
                "text": "hi",
                "start": 0.0,
                "end": 0.2,
                "words": [{"word": "hi", "start": 0.0, "end": 0.2}]
            }]
        }))
        .or_fail_with("parse");
        assert_eq!(transcript.words[0].text, "hi");
    }

    #[test]
    fn parse_reads_xai_word_text() {
        let transcript = parse_verbose_transcript(json!({
            "text": "hello world",
            "language": "en",
            "duration": 1.2,
            "words": [
                {"text": "hello", "start": 0.1, "end": 0.4},
                {"text": "world", "start": 0.5, "end": 0.9}
            ]
        }))
        .or_fail_with("parse");
        assert_eq!(transcript.text, "hello world");
        assert_eq!(transcript.words[0].text, "hello");
        assert_eq!(transcript.words[1].start, 0.5);
    }
}
