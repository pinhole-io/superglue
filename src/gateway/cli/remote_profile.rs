use super::key::{print_models, print_value, resolve_list_key};
use super::proxy::print_proxy;
use super::route::{format_routes, parse_route_steps, route_update};
use super::*;

pub(super) fn model_use_remote(db_args: &DbArgs) -> bool {
    db_args.url.as_ref().is_some_and(|u| !u.is_empty())
        || operator_env_value("SUPERGLUE_GATEWAY_URL").is_some()
}

pub(super) async fn run_model_remote(db_args: &DbArgs, command: ModelCommand) -> GatewayResult<()> {
    match command {
        ModelCommand::List { key, output } => {
            let client = db_args.remote_client()?;
            let api_key = resolve_list_key(db_args, key)?;
            let models = client.list_models(&api_key).await?;
            print_models(&models, output);
        }
    }
    Ok(())
}

pub(super) async fn run_proxy_remote(db_args: &DbArgs, command: ProxyCommand) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        ProxyCommand::Create {
            slug,
            base_url,
            label,
            api_key,
            enabled,
            output,
        } => {
            let record = client
                .create_proxy_provider(
                    &slug,
                    label.as_deref(),
                    &base_url,
                    api_key.as_deref(),
                    enabled,
                )
                .await?;
            print_proxy(&record, output, "Created");
        }
        ProxyCommand::List { output } => {
            let rows = client.list_proxy_providers().await?;
            print_value(&rows, output, |rows| {
                if rows.is_empty() {
                    println!("No proxy providers.");
                    return;
                }
                for row in rows {
                    println!(
                        "{}  enabled={}  key={}  {}",
                        row.slug,
                        row.enabled,
                        row.key_suffix.as_deref().unwrap_or("-"),
                        row.base_url,
                    );
                }
            });
        }
        ProxyCommand::Update {
            slug,
            label,
            base_url,
            api_key,
            clear_api_key,
            enabled,
            output,
        } => {
            if clear_api_key && api_key.is_some() {
                return Err(GatewayError::bad_request(
                    "pass either --api-key or --clear-api-key",
                ));
            }
            let api_key = if clear_api_key {
                Some(String::new())
            } else {
                api_key
            };
            let record = client
                .update_proxy_provider(
                    &slug,
                    label.as_deref(),
                    base_url.as_deref(),
                    api_key.as_deref(),
                    enabled,
                )
                .await?;
            print_proxy(&record, output, "Updated");
        }
        ProxyCommand::Delete { slug } => {
            let deleted = client.delete_proxy_provider(&slug).await?;
            println!("Deleted proxy provider {deleted}");
        }
    }
    Ok(())
}

pub(super) async fn run_user_remote(db_args: &DbArgs, command: UserCommand) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        UserCommand::Create {
            user_id,
            alias,
            profile_id,
            output,
        } => {
            let user = client
                .create_user(&user_id, alias.as_deref(), profile_id.as_deref())
                .await?;
            print_value(&user, output, |u| {
                println!("Created user {} (spend ${:.4})", u.id, u.spend);
                if let Some(a) = &u.alias {
                    println!("  alias: {a}");
                }
                if let Some(p) = &u.profile_id {
                    println!("  profile_id: {p}");
                }
                if let Some(b) = &u.budget_id {
                    println!("  budget_id (from profile): {b}");
                }
            });
        }
        UserCommand::List { output } => {
            let users = client.list_users().await?;
            print_value(&users, output, |users| {
                if users.is_empty() {
                    println!("No users.");
                    return;
                }
                for u in users {
                    println!(
                        "{}  spend=${:.4}  profile={}  budget={}  alias={}",
                        u.id,
                        u.spend,
                        u.profile_id.as_deref().unwrap_or("-"),
                        u.budget_id.as_deref().unwrap_or("-"),
                        u.alias.as_deref().unwrap_or("-"),
                    );
                }
            });
        }
        UserCommand::Update {
            user_id,
            alias,
            profile_id,
            output,
        } => {
            let user = client
                .update_user(
                    &user_id,
                    alias.as_deref(),
                    profile_id.as_ref().map(|p| Some(p.as_str())),
                )
                .await?;
            print_value(&user, output, |u| {
                println!("Updated user {}", u.id);
            });
        }
        UserCommand::Delete { user_id } => {
            let result = client.delete_user(&user_id).await?;
            let keys_deleted = result.keys_deleted;
            println!("Deleted user {user_id} ({keys_deleted} key(s) revoked)");
        }
    }
    Ok(())
}

pub(super) async fn run_profile_remote(
    db_args: &DbArgs,
    command: ProfileCommand,
) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        ProfileCommand::Create {
            name,
            description,
            models,
            routes,
            budget_id,
            max_reasoning_effort,
            enabled,
            output,
        } => {
            let routes = parse_route_steps(&routes)?;
            let profile = client
                .create_profile(CreateProfileParams {
                    name: &name,
                    description: description.as_deref(),
                    allowed_models: &models,
                    routes: &routes,
                    budget_id: budget_id.as_deref(),
                    max_reasoning_effort: max_reasoning_effort.as_deref(),
                    enabled,
                })
                .await?;
            print_value(&profile, output, |p| {
                println!(
                    "Created profile {} ({})  models=[{}]  routes=[{}]  budget={}  reasoning={}  enabled={}",
                    p.id,
                    p.name,
                    p.allowed_models.join(", "),
                    format_routes(&p.routes),
                    p.budget_id.as_deref().unwrap_or("-"),
                    p.max_reasoning_effort.as_deref().unwrap_or("-"),
                    p.enabled,
                );
            });
        }
        ProfileCommand::List { output } => {
            let profiles = client.list_profiles().await?;
            print_value(&profiles, output, |profiles| {
                if profiles.is_empty() {
                    println!("No profiles.");
                    return;
                }
                for p in profiles {
                    println!(
                        "{}  {}  users={}  budget={}  models=[{}]  routes=[{}]  enabled={}",
                        p.id,
                        p.name,
                        p.user_count,
                        p.budget_id.as_deref().unwrap_or("-"),
                        p.allowed_models.join(", "),
                        format_routes(&p.routes),
                        p.enabled,
                    );
                }
            });
        }
        ProfileCommand::Update {
            id,
            name,
            description,
            models,
            routes,
            clear_routes,
            budget_id,
            max_reasoning_effort,
            enabled,
            output,
        } => {
            let models_update = if models.is_empty() {
                None
            } else {
                Some(models.as_slice())
            };
            let parsed_routes = parse_route_steps(&routes)?;
            let routes_update = route_update(clear_routes, &routes, &parsed_routes)?;
            let profile = client
                .update_profile(UpdateProfileParams {
                    profile_id: &id,
                    name: name.as_deref(),
                    description: description.as_ref().map(|d| Some(d.as_str())),
                    allowed_models: models_update,
                    routes: routes_update,
                    budget_id: budget_id.as_ref().map(|b| Some(b.as_str())),
                    max_reasoning_effort: max_reasoning_effort.as_ref().map(|e| Some(e.as_str())),
                    enabled,
                })
                .await?;
            print_value(&profile, output, |p| {
                println!("Updated profile {} ({})", p.id, p.name);
            });
        }
        ProfileCommand::Delete { id } => {
            let result = client.delete_profile(&id).await?;
            println!(
                "Deleted profile {} ({} user link(s) cleared)",
                result.deleted, result.users_cleared
            );
        }
    }
    Ok(())
}

pub(super) async fn run_key_remote(db_args: &DbArgs, command: KeyCommand) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        KeyCommand::Create {
            user_id,
            models,
            name,
            expires_at,
            output,
        } => {
            let created: serde_json::Value = client
                .create_key(&user_id, &models, name.as_deref(), expires_at.as_deref())
                .await?;
            print_value(&created, output, |v| {
                println!("Created API key (save the key — shown once):");
                println!("  id: {}", v["id"].as_str().unwrap_or("-"));
                println!("  key: {}", v["key"].as_str().unwrap_or("-"));
                println!("  prefix: {}", v["key_prefix"].as_str().unwrap_or("-"));
                println!("  user_id: {}", v["user_id"].as_str().unwrap_or("-"));
                if let Some(models) = v["allowed_models"].as_array() {
                    let joined: Vec<_> = models.iter().filter_map(|m| m.as_str()).collect();
                    println!("  models: {}", joined.join(", "));
                }
            });
        }
        KeyCommand::List { output } => {
            let keys = client.list_keys().await?;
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
            let key = client
                .update_key(
                    &id,
                    active,
                    models_update,
                    expires_at.as_ref().map(|e| Some(e.as_str())),
                    None,
                )
                .await?;
            print_value(&key, output, |k| {
                println!("Updated key {} ({})", k.id, k.key_prefix);
            });
        }
        KeyCommand::Delete { id } => {
            client.delete_key(&id).await?;
            println!("Deleted key {id}");
        }
    }
    Ok(())
}
