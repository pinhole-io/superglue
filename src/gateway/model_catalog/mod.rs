//! Upstream model catalog for unrestricted keys and provider wildcards.

use std::collections::{HashMap, HashSet};
use std::str::FromStr;
use std::sync::Arc;

use futures_util::future::join_all;
use secrecy::ExposeSecret;
use serde_json::{Value, json};
use tracing::warn;

use crate::gateway::auth::AuthContext;
use crate::gateway::error::{GatewayError, GatewayResult};
use crate::gateway::model_access::{is_allowed, is_unrestricted};
use crate::gateway::proxy_provider::{self, ProxyListTarget};
use crate::http::{HttpClient, join_base_url};
use crate::providers::{ProviderCredentials, ProviderId};

mod model;

pub use model::fetch_provider_models_for_status;
pub(crate) use model::{fetch_provider_models, fetch_proxy_models};
use model::{
    load_provider_models_arc, load_proxy_models_arc, proxy_slug_for_literal, queue_glob_fetch,
};

/// Model list entries for exact route ids.
///
/// A glob id is omitted. The list returns concrete model ids only.
pub fn entries_for_ids(ids: &[String]) -> Vec<Value> {
    ids.iter()
        .filter(|id| !is_glob(id))
        .map(|id| model_entry(id))
        .collect()
}

fn is_glob(id: &str) -> bool {
    id.contains('*')
}

fn model_entry(id: &str) -> Value {
    model_entry_with_context(id, None)
}

fn model_entry_with_context(id: &str, context_length: Option<u32>) -> Value {
    let capabilities = match id
        .split_once(':')
        .and_then(|(_, model)| model.strip_prefix("embedding:"))
    {
        Some(model) if !model.is_empty() && !model.contains('*') => vec!["embedding"],
        _ => Vec::new(),
    };
    let mut entry = json!({
        "id": id,
        "object": "model",
        "owned_by": "superglue-gateway",
        "capabilities": capabilities,
    });
    if let Some(tokens) = context_length.filter(|n| *n > 0) {
        entry["context_length"] = json!(tokens);
    }
    entry
}

/// Positive context window from an upstream model object.
fn upstream_context_length(entry: &Value) -> Option<u32> {
    let value = entry.get("context_length")?;
    let n = value
        .as_u64()
        .or_else(|| value.as_i64().and_then(|n| u64::try_from(n).ok()))?;
    u32::try_from(n).ok().filter(|n| *n > 0)
}

/// Window for a literal allowlisted id from a provider catalog map.
fn context_for_literal(id: &str, windows: &HashMap<String, u32>) -> Option<u32> {
    if let Some(tokens) = windows.get(id).copied().filter(|n| *n > 0) {
        return Some(tokens);
    }
    // `openai:embedding:text-embedding-3-small` matches upstream `openai:text-embedding-3-small`.
    let (provider, rest) = id.split_once(':')?;
    let model = rest.strip_prefix("embedding:")?;
    if model.is_empty() {
        return None;
    }
    windows
        .get(&format!("{provider}:{model}"))
        .copied()
        .filter(|n| *n > 0)
}

fn record_windows(models: &[Value], windows: &mut HashMap<String, u32>) {
    for model in models {
        let Some(id) = model.get("id").and_then(Value::as_str) else {
            continue;
        };
        let Some(tokens) = model
            .get("context_length")
            .and_then(|value| {
                value
                    .as_u64()
                    .or_else(|| value.as_i64().and_then(|n| u64::try_from(n).ok()))
            })
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
        else {
            continue;
        };
        windows.insert(id.to_string(), tokens);
    }
}

fn provider_for_model_id(id: &str) -> Option<ProviderId> {
    let (prefix, _) = id.split_once(':')?;
    ProviderId::from_str(prefix).ok()
}

fn dedupe_sort_models(models: &mut Vec<Value>) {
    models.retain(|model| model["id"].as_str().is_some_and(|id| !is_glob(id)));
    models.sort_by(|a, b| {
        a["id"]
            .as_str()
            .unwrap_or_default()
            .cmp(b["id"].as_str().unwrap_or_default())
    });
    models.dedup_by(|a, b| a["id"] == b["id"]);
}

fn catalog_models_matching_globs(models: &[Value], globs: &[String]) -> Vec<Value> {
    models
        .iter()
        .filter(|model| {
            model["id"]
                .as_str()
                .is_some_and(|id| !is_glob(id) && is_allowed(id, globs))
        })
        .cloned()
        .collect()
}

/// List builtin and proxy models for a gateway caller.
pub async fn list_gateway_models(
    http: &HttpClient,
    proxy_http: &HttpClient,
    credentials: &ProviderCredentials,
    auth: &AuthContext,
    cache: Option<&super::catalog_cache::ModelCatalogCache>,
    proxies: &[ProxyListTarget],
) -> GatewayResult<Vec<Value>> {
    assemble_model_list(http, proxy_http, credentials, auth, cache, proxies).await
}

async fn assemble_model_list(
    http: &HttpClient,
    proxy_http: &HttpClient,
    credentials: &ProviderCredentials,
    auth: &AuthContext,
    cache: Option<&super::catalog_cache::ModelCatalogCache>,
    proxies: &[ProxyListTarget],
) -> GatewayResult<Vec<Value>> {
    if is_unrestricted(&auth.allowed_models) {
        return list_all_provider_models(http, proxy_http, credentials, cache, proxies).await;
    }

    let patterns = auth.allowed_models.as_deref().unwrap_or(&[]);
    if patterns.iter().any(|p| p == "*") {
        return list_all_provider_models(http, proxy_http, credentials, cache, proxies).await;
    }

    let mut result = Vec::new();
    let mut fetch_providers = HashSet::new();
    let mut fetch_proxy_slugs = HashSet::new();
    let mut literals = Vec::new();
    let mut globs = Vec::new();
    let mut enrich_providers = HashSet::new();
    let mut enrich_proxy_slugs = HashSet::new();

    for pattern in patterns {
        if is_glob(pattern) {
            if queue_glob_fetch(
                pattern,
                proxies,
                &mut fetch_providers,
                &mut fetch_proxy_slugs,
            ) {
                globs.push(pattern.to_string());
            } else {
                warn!(pattern = %pattern, "skipping a model glob with no catalog");
            }
            continue;
        }
        if let Some(provider) = provider_for_model_id(pattern) {
            enrich_providers.insert(provider);
        } else if let Some(slug) = proxy_slug_for_literal(pattern, proxies) {
            enrich_proxy_slugs.insert(slug);
        }
        literals.push(pattern.to_string());
    }

    let mut windows = HashMap::new();
    let (provider_results, proxy_results, enrich_proxy_results, enrich_provider_results) = tokio::join!(
        join_all(fetch_providers.iter().copied().map(|provider| async move {
            (
                provider,
                load_provider_models_arc(http, credentials, provider, cache).await,
            )
        })),
        join_all(fetch_proxy_slugs.iter().filter_map(|slug| {
            proxies
                .iter()
                .find(|proxy| proxy.slug == *slug)
                .map(|target| async move {
                    (
                        slug.as_str(),
                        load_proxy_models_arc(proxy_http, target, cache).await,
                    )
                })
        })),
        join_all(
            enrich_proxy_slugs
                .difference(&fetch_proxy_slugs)
                .filter_map(|slug| {
                    proxies
                        .iter()
                        .find(|proxy| proxy.slug == *slug)
                        .map(|target| async move {
                            (
                                slug.as_str(),
                                load_proxy_models_arc(proxy_http, target, cache).await,
                            )
                        })
                })
        ),
        join_all(
            enrich_providers
                .difference(&fetch_providers)
                .copied()
                .filter(|provider| credentials.has_key(*provider))
                .map(|provider| async move {
                    (
                        provider,
                        load_provider_models_arc(http, credentials, provider, cache).await,
                    )
                }),
        ),
    );

    for (provider, res) in provider_results {
        match res {
            Ok(models) => {
                record_windows(&models, &mut windows);
                result.extend(catalog_models_matching_globs(&models, &globs));
            }
            Err(err) => warn!(
                provider = %provider,
                error = %err,
                "failed to expand a provider model glob"
            ),
        }
    }

    for (slug, res) in proxy_results {
        match res {
            Ok(models) => {
                record_windows(&models, &mut windows);
                result.extend(catalog_models_matching_globs(&models, &globs));
            }
            Err(err) => warn!(
                slug = %slug,
                error = %err,
                "failed to expand a proxy model glob"
            ),
        }
    }

    for (slug, res) in enrich_proxy_results {
        match res {
            Ok(models) => record_windows(&models, &mut windows),
            Err(err) => warn!(
                slug = %slug,
                error = %err,
                "failed to enrich literal proxy model context windows"
            ),
        }
    }

    for (provider, res) in enrich_provider_results {
        match res {
            Ok(models) => record_windows(&models, &mut windows),
            Err(err) => warn!(
                provider = %provider,
                error = %err,
                "failed to enrich literal model context windows"
            ),
        }
    }

    for id in literals {
        let context_length = context_for_literal(&id, &windows);
        result.push(model_entry_with_context(&id, context_length));
    }

    dedupe_sort_models(&mut result);
    Ok(result)
}

async fn list_all_provider_models(
    http: &HttpClient,
    proxy_http: &HttpClient,
    credentials: &ProviderCredentials,
    cache: Option<&super::catalog_cache::ModelCatalogCache>,
    proxies: &[ProxyListTarget],
) -> GatewayResult<Vec<Value>> {
    let (provider_results, proxy_results) = tokio::join!(
        join_all(
            ProviderId::ALL
                .into_iter()
                .filter(|provider| credentials.has_key(*provider))
                .map(|provider| async move {
                    (
                        provider,
                        load_provider_models_arc(http, credentials, provider, cache).await,
                    )
                }),
        ),
        join_all(proxies.iter().map(|target| async move {
            (
                target.slug.as_str(),
                load_proxy_models_arc(proxy_http, target, cache).await,
            )
        })),
    );
    let mut result = Vec::new();
    for (provider, res) in provider_results {
        match res {
            Ok(models) => result.extend(models.iter().cloned()),
            Err(e) => warn!(provider = %provider, error = %e, "failed to list upstream models"),
        }
    }
    for (slug, res) in proxy_results {
        match res {
            Ok(models) => result.extend(models.iter().cloned()),
            Err(err) => warn!(
                slug = %slug,
                error = %err,
                "failed to list proxy models"
            ),
        }
    }
    dedupe_sort_models(&mut result);
    Ok(result)
}

#[cfg(test)]
mod tests;
