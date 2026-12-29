use super::types::KeyCreateOutput;
use super::*;

pub(super) fn resolve_list_key(db_args: &DbArgs, key: Option<String>) -> GatewayResult<String> {
    key.filter(|k| !k.is_empty())
        .or_else(|| db_args.master_key.clone())
        .or_else(|| std::env::var("GATEWAY_MASTER_KEY").ok())
        .or_else(|| operator_env_value("GATEWAY_MASTER_KEY"))
        .filter(|k| !k.is_empty())
        .ok_or_else(|| {
            GatewayError::Internal(
                "API key required for model list (--key or GATEWAY_MASTER_KEY)".into(),
            )
        })
}

pub(super) fn master_key_hash(db_args: &DbArgs) -> GatewayResult<[u8; 32]> {
    let master = db_args
        .master_key
        .clone()
        .or_else(|| std::env::var("GATEWAY_MASTER_KEY").ok())
        .or_else(|| operator_env_value("GATEWAY_MASTER_KEY"))
        .filter(|k| !k.is_empty())
        .ok_or_else(|| {
            GatewayError::Internal(
                "master key required for local model list (GATEWAY_MASTER_KEY)".into(),
            )
        })?;
    Ok(crate::gateway::auth::hash_key(&master))
}

pub(super) fn open_db(path: &PathBuf) -> GatewayResult<Database> {
    Database::open(path)
}

pub(super) fn run_key(path: &PathBuf, command: KeyCommand) -> GatewayResult<()> {
    let db = open_db(path)?;
    match command {
        KeyCommand::Create {
            user_id,
            models,
            name,
            expires_at,
            output,
        } => {
            let mut allowed_models = models;
            let mut metadata_json: Option<String> = None;
            if allowed_models.is_empty() {
                let Some(profile) = db.enabled_profile_for_user(&user_id)? else {
                    return Err(GatewayError::bad_request(
                        "allowed_models must contain at least one pattern (or assign an enabled profile to the user)",
                    ));
                };
                if profile.allowed_models.is_empty() && profile.routes.is_empty() {
                    return Err(GatewayError::bad_request(
                        "allowed_models must contain at least one pattern (or assign an enabled profile to the user)",
                    ));
                }
                allowed_models = profile.allowed_models;
                if let Some(effort) = profile.max_reasoning_effort {
                    metadata_json =
                        Some(serde_json::json!({ "max_reasoning_effort": effort }).to_string());
                }
            }
            let result = db.create_api_key(
                name.as_deref(),
                &user_id,
                &allowed_models,
                expires_at.as_deref(),
                metadata_json.as_deref(),
            )?;
            let out = KeyCreateOutput {
                id: result.id.clone(),
                key: result.plaintext_key.clone(),
                key_prefix: result.key_prefix.clone(),
                user_id: user_id.clone(),
                allowed_models: allowed_models.clone(),
            };
            print_value(&out, output, |o| {
                println!("Created API key (save the key — shown once):");
                println!("  id: {}", o.id);
                println!("  key: {}", o.key);
                println!("  prefix: {}", o.key_prefix);
                println!("  user_id: {}", o.user_id);
                println!("  models: {}", o.allowed_models.join(", "));
            });
        }
        KeyCommand::List { output } => {
            let keys = db.list_api_keys()?;
            print_value(&keys, output, |keys| {
                if keys.is_empty() {
                    println!("No API keys.");
                    return;
                }
                for k in keys {
                    println!(
                        "{}  {}  user={}  active={}  models=[{}]",
                        k.id,
                        k.key_prefix,
                        k.user_id,
                        k.active,
                        k.allowed_models.join(", "),
                    );
                }
            });
        }
        KeyCommand::Update {
            id,
            active,
            models,
            expires_at,
            output,
        } => {
            let models_update = if models.is_empty() {
                None
            } else {
                Some(models.as_slice())
            };
            let expires_update = expires_at.as_ref().map(|e| Some(e.as_str()));
            let key = db.update_api_key(&id, active, models_update, expires_update, None)?;
            print_value(&key, output, |k| {
                println!("Updated key {} ({})", k.id, k.key_prefix);
            });
        }
        KeyCommand::Delete { id } => {
            db.delete_api_key(&id)?;
            println!("Deleted key {id}");
        }
    }
    Ok(())
}

pub(super) fn run_usage(path: &PathBuf, command: UsageCommand) -> GatewayResult<()> {
    let db = open_db(path)?;
    match command {
        UsageCommand::List {
            user_id,
            key_id,
            limit,
            output,
        } => {
            let logs = db.list_usage(user_id.as_deref(), key_id.as_deref(), limit)?;
            print_value(&logs, output, |logs| {
                if logs.is_empty() {
                    println!("No usage logs.");
                    return;
                }
                for log in logs {
                    println!(
                        "{}  user={}  model={}  tokens={}/{}  cost=${:.4}  at={}",
                        log.id,
                        log.user_id,
                        log.model,
                        log.prompt_tokens,
                        log.completion_tokens,
                        log.cost_usd,
                        log.created_at,
                    );
                }
            });
        }
        UsageCommand::PruneZero { output } => {
            let deleted = db.delete_zero_cost_usage()?;
            print_value(&serde_json::json!({ "deleted": deleted }), output, |v| {
                let deleted = v["deleted"].as_u64().unwrap_or(0);
                println!("Deleted {deleted} zero-cost usage row(s).");
            });
        }
    }
    Ok(())
}

pub(super) async fn run_model_local(db_args: &DbArgs, command: ModelCommand) -> GatewayResult<()> {
    match command {
        ModelCommand::List { key, output } => {
            let api_key = resolve_list_key(db_args, key)?;
            let db = open_db(&db_args.db)?;
            let auth =
                crate::gateway::auth::authenticate(&db, &api_key, &master_key_hash(db_args)?)?;
            let http = crate::http::HttpClient::new(crate::http::ClientConfig::default())
                .map_err(|e| GatewayError::Internal(e.to_string()))?;
            let proxy_http = crate::http::HttpClient::new_without_redirects(
                crate::http::ClientConfig::default(),
            )
            .map_err(|e| GatewayError::Internal(e.to_string()))?;
            let credentials = crate::providers::ProviderCredentials::from_env();
            let master = require_master_key(db_args)?;
            let proxies = crate::gateway::proxy_provider::enabled_list_targets(&db, &master)?;
            let models = crate::gateway::model_catalog::list_gateway_models(
                &http,
                &proxy_http,
                &credentials,
                &auth,
                None,
                &proxies,
            )
            .await?;
            print_models(&models, output);
        }
    }
    Ok(())
}

pub(super) fn require_master_key(db_args: &DbArgs) -> GatewayResult<String> {
    db_args
        .master_key
        .clone()
        .or_else(|| std::env::var("GATEWAY_MASTER_KEY").ok())
        .or_else(|| operator_env_value("GATEWAY_MASTER_KEY"))
        .filter(|key| !key.is_empty())
        .ok_or_else(|| {
            GatewayError::Internal(
                "master key required to manage proxy providers (GATEWAY_MASTER_KEY)".into(),
            )
        })
}

pub(super) fn print_json(value: &(impl Serialize + ?Sized)) {
    match serde_json::to_string_pretty(value) {
        Ok(json) => println!("{json}"),
        Err(err) => eprintln!("error: serialize output: {err}"),
    }
}

pub(super) fn print_models(models: &[serde_json::Value], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            print_json(models);
        }
        OutputFormat::Pretty => {
            if models.is_empty() {
                println!("No models.");
                return;
            }
            for model in models {
                println!("{}", model["id"].as_str().unwrap_or("-"));
            }
        }
    }
}

pub(super) fn print_value<T: Serialize>(value: &T, format: OutputFormat, pretty: impl FnOnce(&T)) {
    match format {
        OutputFormat::Json => {
            print_json(value);
        }
        OutputFormat::Pretty => pretty(value),
    }
}
