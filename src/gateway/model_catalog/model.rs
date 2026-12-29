use super::*;

pub(super) fn queue_glob_fetch(
    pattern: &str,
    proxies: &[ProxyListTarget],
    fetch_providers: &mut HashSet<ProviderId>,
    fetch_proxy_slugs: &mut HashSet<String>,
) -> bool {
    let Some((prefix, _)) = pattern.split_once(':') else {
        return false;
    };
    if let Ok(provider) = ProviderId::from_str(prefix) {
        fetch_providers.insert(provider);
        return true;
    }
    let slug = prefix.to_ascii_lowercase();
    if proxies.iter().any(|proxy| proxy.slug == slug) {
        fetch_proxy_slugs.insert(slug);
        return true;
    }
    false
}

pub(super) fn proxy_slug_for_literal(pattern: &str, proxies: &[ProxyListTarget]) -> Option<String> {
    let (prefix, _) = pattern.split_once(':')?;
    let slug = prefix.to_ascii_lowercase();
    if ProviderId::from_str(&slug).is_ok() {
        return None;
    }
    proxies
        .iter()
        .find(|proxy| proxy.slug == slug)
        .map(|proxy| proxy.slug.clone())
}

pub(super) async fn load_proxy_models_arc(
    http: &HttpClient,
    target: &ProxyListTarget,
    cache: Option<&super::super::catalog_cache::ModelCatalogCache>,
) -> GatewayResult<Arc<Vec<Value>>> {
    if let Some(cache) = cache {
        return cache.proxy_models_arc(http, target).await;
    }
    Ok(Arc::new(fetch_proxy_models(http, target).await?))
}

pub(crate) async fn fetch_proxy_models(
    http: &HttpClient,
    target: &ProxyListTarget,
) -> GatewayResult<Vec<Value>> {
    let url = proxy_provider::join_proxy_url(&target.base_url, "/v1/models");
    let bearer = target
        .api_key
        .as_ref()
        .map(|key| format!("Bearer {}", key.expose_secret()));
    let headers: Vec<(&str, &str)> = match bearer.as_deref() {
        Some(value) => vec![("Authorization", value)],
        None => Vec::new(),
    };
    let header_ref = if headers.is_empty() {
        None
    } else {
        Some(headers.as_slice())
    };
    let bytes = http
        .get_with_headers(&url, header_ref)
        .await
        .map_err(|e| GatewayError::upstream(e.to_string()))?;
    let body: Value = serde_json::from_slice(&bytes)
        .map_err(|e| GatewayError::Internal(format!("invalid models JSON: {e}")))?;
    let models = body["data"]
        .as_array()
        .ok_or_else(|| GatewayError::upstream("upstream models response missing data array"))?;
    Ok(models
        .iter()
        .filter_map(|entry| {
            let id = entry["id"].as_str()?;
            Some(model_entry_with_context(
                &format!("{}:{id}", target.slug),
                upstream_context_length(entry),
            ))
        })
        .collect())
}

pub(super) async fn load_provider_models_arc(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    provider: ProviderId,
    cache: Option<&super::super::catalog_cache::ModelCatalogCache>,
) -> GatewayResult<Arc<Vec<Value>>> {
    if let Some(cache) = cache {
        return cache.provider_models_arc(http, credentials, provider).await;
    }
    Ok(Arc::new(
        fetch_provider_models(http, credentials, provider).await?,
    ))
}

pub(crate) async fn fetch_provider_models(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    provider: ProviderId,
) -> GatewayResult<Vec<Value>> {
    if provider == ProviderId::TypeSafe {
        return fetch_typesafe_models(http, credentials).await;
    }
    if provider == ProviderId::Bedrock {
        return fetch_bedrock_models(http, credentials).await;
    }
    if !provider.lists_models() {
        return Ok(Vec::new());
    }

    let key = credentials
        .key_for(provider)
        .map_err(|e| GatewayError::Internal(e.to_string()))?;
    let base = credentials.base_url_for(provider);
    let url = join_base_url(&base, "/v1/models");
    let bearer = format!("Bearer {}", key.expose_secret());

    let headers: Vec<(&str, &str)> = match provider {
        ProviderId::Anthropic => vec![
            ("x-api-key", key.expose_secret()),
            ("anthropic-version", "2023-06-01"),
        ],
        _ => vec![("Authorization", bearer.as_str())],
    };

    let bytes = http
        .get_with_headers(&url, Some(&headers))
        .await
        .map_err(|e| GatewayError::upstream(e.to_string()))?;
    let body: Value = serde_json::from_slice(&bytes)
        .map_err(|e| GatewayError::Internal(format!("invalid models JSON: {e}")))?;

    let models = body["data"]
        .as_array()
        .ok_or_else(|| GatewayError::upstream("upstream models response missing data array"))?;

    Ok(models
        .iter()
        .filter_map(|entry| {
            let id = entry["id"].as_str()?;
            Some(model_entry_with_context(
                &format!("{}:{id}", provider.as_str()),
                upstream_context_length(entry),
            ))
        })
        .collect())
}

pub(super) async fn fetch_typesafe_models(
    http: &HttpClient,
    credentials: &ProviderCredentials,
) -> GatewayResult<Vec<Value>> {
    match fetch_typesafe_models_inner(http, credentials).await {
        Ok(models) if !models.is_empty() => Ok(models),
        _ => Ok(vec![model_entry("typesafe:jev-latest")]),
    }
}

pub(super) async fn fetch_typesafe_models_inner(
    http: &HttpClient,
    credentials: &ProviderCredentials,
) -> GatewayResult<Vec<Value>> {
    let key = credentials
        .key_for(ProviderId::TypeSafe)
        .map_err(|e| GatewayError::Internal(e.to_string()))?;
    let base = credentials.base_url_for(ProviderId::TypeSafe);
    let url = join_base_url(&base, "/v1/models");
    let bearer = format!("Bearer {}", key.expose_secret());
    let bytes = http
        .get_with_headers(&url, Some(&[("Authorization", bearer.as_str())]))
        .await
        .map_err(|e| GatewayError::upstream(e.to_string()))?;
    let body: Value = serde_json::from_slice(&bytes)
        .map_err(|e| GatewayError::Internal(format!("invalid models JSON: {e}")))?;

    let from_models = body["models"].as_array().map(|entries| {
        entries
            .iter()
            .filter_map(|entry| {
                let id = entry["name"].as_str().or_else(|| entry["id"].as_str())?;
                Some(model_entry_with_context(
                    &format!("typesafe:{id}"),
                    upstream_context_length(entry),
                ))
            })
            .collect::<Vec<_>>()
    });
    if let Some(models) = from_models.filter(|models| !models.is_empty()) {
        return Ok(models);
    }

    let from_data = body["data"].as_array().map(|entries| {
        entries
            .iter()
            .filter_map(|entry| {
                let id = entry["id"].as_str().or_else(|| entry["name"].as_str())?;
                Some(model_entry_with_context(
                    &format!("typesafe:{id}"),
                    upstream_context_length(entry),
                ))
            })
            .collect::<Vec<_>>()
    });
    Ok(from_data.unwrap_or_default())
}

pub(super) async fn fetch_bedrock_models(
    http: &HttpClient,
    credentials: &ProviderCredentials,
) -> GatewayResult<Vec<Value>> {
    use crate::providers::bedrock::{
        MAX_PROFILE_PAGES, bedrock_hosts, catalog_models, foundation_models_url,
        inference_profiles_url, page_token,
    };

    let key = credentials
        .key_for(ProviderId::Bedrock)
        .map_err(|error| GatewayError::Internal(error.to_string()))?;
    let hosts = bedrock_hosts(&credentials.base_url_for(ProviderId::Bedrock));
    let bearer = format!("Bearer {}", key.expose_secret());
    let headers = [("Authorization", bearer.as_str())];

    let foundation_url = foundation_models_url(&hosts.control);
    let first_profiles_url = inference_profiles_url(&hosts.control, None)
        .map_err(|_| GatewayError::upstream("invalid inference profile page token"))?;

    let (foundation_res, first_page_res) = tokio::join!(
        http.get_with_headers(&foundation_url, Some(&headers)),
        http.get_with_headers(&first_profiles_url, Some(&headers)),
    );
    let foundation_bytes =
        foundation_res.map_err(|error| GatewayError::upstream(error.to_string()))?;
    let foundation: Value = serde_json::from_slice(&foundation_bytes)
        .map_err(|error| GatewayError::Internal(format!("invalid models JSON: {error}")))?;

    let first_page_bytes =
        first_page_res.map_err(|error| GatewayError::upstream(error.to_string()))?;
    let first_page: Value = serde_json::from_slice(&first_page_bytes)
        .map_err(|error| GatewayError::Internal(format!("invalid models JSON: {error}")))?;
    let mut token = page_token(&first_page)
        .map_err(|_| GatewayError::upstream("invalid inference profile page token"))?;
    let mut profile_pages = vec![first_page];

    for _ in 1..MAX_PROFILE_PAGES {
        let Some(next) = token.as_deref() else {
            break;
        };
        let url = inference_profiles_url(&hosts.control, Some(next))
            .map_err(|_| GatewayError::upstream("invalid inference profile page token"))?;
        let bytes = http
            .get_with_headers(&url, Some(&headers))
            .await
            .map_err(|error| GatewayError::upstream(error.to_string()))?;
        let page: Value = serde_json::from_slice(&bytes)
            .map_err(|error| GatewayError::Internal(format!("invalid models JSON: {error}")))?;
        token = page_token(&page)
            .map_err(|_| GatewayError::upstream("invalid inference profile page token"))?;
        profile_pages.push(page);
    }

    let models = catalog_models(&foundation, &profile_pages)
        .map_err(|_| GatewayError::upstream("invalid bedrock model list"))?;
    Ok(models
        .into_iter()
        .map(|model| {
            let id = if model.embedding {
                format!("bedrock:embedding:{}", model.id)
            } else {
                format!("bedrock:{}", model.id)
            };
            model_entry(&id)
        })
        .collect())
}

/// Probe upstream catalog for admin provider status (returns model count).
pub async fn fetch_provider_models_for_status(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    provider: ProviderId,
    cache: &super::super::catalog_cache::ModelCatalogCache,
) -> GatewayResult<u32> {
    let models = cache
        .provider_models_arc(http, credentials, provider)
        .await?;
    Ok(u32::try_from(models.len()).unwrap_or(u32::MAX))
}
