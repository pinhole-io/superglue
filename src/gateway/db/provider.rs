use super::*;

/// Inputs for [`Database::record_usage`].
#[derive(Debug, Clone, Copy)]
pub struct RecordUsageParams<'a> {
    pub key_id: Option<&'a str>,
    pub user_id: &'a str,
    pub model: &'a str,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cost_usd: f64,
    pub request_id: &'a str,
}

/// The live route step for one user, plus the profile reasoning cap.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveChatRoute {
    pub model: String,
    pub reasoning_effort: Option<String>,
    pub max_reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileRecord {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub budget_id: Option<String>,
    pub max_reasoning_effort: Option<String>,
    pub enabled: bool,
    pub allowed_models: Vec<String>,
    #[serde(default)]
    pub routes: Vec<ProfileRouteStep>,
    pub user_count: u32,
    pub created_at: String,
}

/// Public proxy provider row. The upstream API key is never included.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyProviderRecord {
    pub slug: String,
    pub label: String,
    pub base_url: String,
    pub key_suffix: Option<String>,
    pub enabled: bool,
    pub created_at: String,
    pub updated_at: String,
}

/// Stored proxy provider, including the sealed upstream API key.
#[derive(Debug, Clone)]
pub struct ProxyProviderStored {
    pub slug: String,
    pub label: String,
    pub base_url: String,
    pub api_key_nonce: Option<Vec<u8>>,
    pub api_key_ciphertext: Option<Vec<u8>>,
    pub key_suffix: Option<String>,
    pub enabled: bool,
    pub created_at: String,
    pub updated_at: String,
}

impl ProxyProviderStored {
    #[must_use]
    pub fn public_record(&self) -> ProxyProviderRecord {
        ProxyProviderRecord {
            slug: self.slug.clone(),
            label: self.label.clone(),
            base_url: self.base_url.clone(),
            key_suffix: self.key_suffix.clone(),
            enabled: self.enabled,
            created_at: self.created_at.clone(),
            updated_at: self.updated_at.clone(),
        }
    }
}

/// Values written when a proxy provider is created.
pub struct NewProxyProvider {
    pub slug: String,
    pub label: String,
    pub base_url: String,
    pub api_key_nonce: Option<Vec<u8>>,
    pub api_key_ciphertext: Option<Vec<u8>>,
    pub key_suffix: Option<String>,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetRecord {
    pub id: String,
    pub max_budget: f64,
    pub duration_sec: i64,
    pub enforce: bool,
    pub created_at: String,
}

#[derive(Debug, Clone)]
pub struct ApiKeyRecord {
    pub id: String,
    pub key_prefix: String,
    pub name: Option<String>,
    pub user_id: String,
    pub active: i32,
    pub expires_at: Option<String>,
    pub metadata_json: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKeyListItem {
    pub id: String,
    pub key_prefix: String,
    pub name: Option<String>,
    pub user_id: String,
    pub active: bool,
    pub expires_at: Option<String>,
    pub metadata_json: Option<String>,
    pub allowed_models: Vec<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageRecord {
    pub id: String,
    pub key_id: Option<String>,
    pub user_id: String,
    pub model: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cost_usd: f64,
    pub request_id: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone)]
pub struct CreateKeyResult {
    pub id: String,
    pub plaintext_key: String,
    pub key_prefix: String,
}
