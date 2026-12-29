use super::key::{open_db, print_value, run_key, run_model_local, run_usage};
use super::proxy::run_proxy;
use super::remote_budget::{run_budget_remote, run_usage_remote};
use super::remote_profile::{
    model_use_remote, run_key_remote, run_model_remote, run_profile_remote, run_proxy_remote,
    run_user_remote,
};
use super::*;

/// Run a gateway CLI command.
pub async fn execute(db_args: &DbArgs, command: GatewayCommand) -> Result<(), GatewayError> {
    match command {
        GatewayCommand::Serve {
            addr,
            master_key,
            tls_cert,
            tls_key,
            #[cfg(feature = "capture")]
            capture_s3_bucket,
            #[cfg(feature = "capture")]
            capture_s3_prefix,
        } => {
            let tls = crate::gateway::config::TlsConfig::from_parts(tls_cert, tls_key)?;
            #[cfg(feature = "capture")]
            {
                let mut config = GatewayConfig::new(addr, db_args.db.clone(), master_key);
                config.tls = tls;
                config.capture = crate::gateway::capture::CaptureConfig::from_serve_args(
                    &db_args.db,
                    capture_s3_bucket,
                    capture_s3_prefix,
                )?;
                serve(config).await
            }
            #[cfg(not(feature = "capture"))]
            {
                let mut config = GatewayConfig::new(addr, db_args.db.clone(), master_key);
                config.tls = tls;
                serve(config).await
            }
        }
        GatewayCommand::User { command } => {
            if db_args.url.is_some() {
                run_user_remote(db_args, command).await
            } else {
                run_user(&db_args.db, command)
            }
        }
        GatewayCommand::Key { command } => {
            if db_args.url.is_some() {
                run_key_remote(db_args, command).await
            } else {
                run_key(&db_args.db, command)
            }
        }
        GatewayCommand::Budget { command } => {
            if db_args.url.is_some() {
                run_budget_remote(db_args, command).await
            } else {
                run_budget(&db_args.db, command)
            }
        }
        GatewayCommand::Profile { command } => {
            if db_args.url.is_some() {
                run_profile_remote(db_args, command).await
            } else {
                run_profile(&db_args.db, command)
            }
        }
        GatewayCommand::Usage { command } => {
            if db_args.url.is_some() {
                run_usage_remote(db_args, command).await
            } else {
                run_usage(&db_args.db, command)
            }
        }
        GatewayCommand::Model { command } => {
            if model_use_remote(db_args) {
                run_model_remote(db_args, command).await
            } else {
                run_model_local(db_args, command).await
            }
        }
        GatewayCommand::Proxy { command } => {
            if db_args.url.is_some() {
                run_proxy_remote(db_args, command).await
            } else {
                run_proxy(db_args, command)
            }
        }
        #[cfg(feature = "capture")]
        GatewayCommand::Capture { command } => run_capture(command),
    }
}

#[cfg(feature = "capture")]
pub(super) fn run_capture(command: CaptureCommand) -> GatewayResult<()> {
    use secrecy::ExposeSecret;

    match command {
        CaptureCommand::Keygen { output } => {
            let kp = crate::gateway::capture::CaptureKeyPair::generate()
                .map_err(|e| GatewayError::Internal(format!("capture keygen failed: {e}")))?;
            let public_key = kp.public_key.encode();
            let private_key = kp.private_key.encode();
            #[derive(Serialize)]
            struct KeygenOutput<'a> {
                public_key: &'a str,
                private_key: &'a str,
            }
            let payload = KeygenOutput {
                public_key: &public_key,
                private_key: private_key.expose_secret(),
            };
            print_value(&payload, output, |out| {
                println!("SUPERGLUE_CAPTURE_PUBLIC_KEY={}", out.public_key);
                println!("SUPERGLUE_CAPTURE_PRIVATE_KEY={}", out.private_key);
            });
            Ok(())
        }
    }
}

pub(super) fn run_user(path: &PathBuf, command: UserCommand) -> GatewayResult<()> {
    let db = open_db(path)?;
    match command {
        UserCommand::Create {
            user_id,
            alias,
            profile_id,
            output,
        } => {
            let user = db.create_user(&user_id, alias.as_deref(), profile_id.as_deref())?;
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
            let users = db.list_users()?;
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
            let alias_update = alias.as_ref().map(|a| Some(a.as_str()));
            let profile_update = profile_id.as_ref().map(|p| Some(p.as_str()));
            let user = db.update_user(&user_id, alias_update, profile_update)?;
            print_value(&user, output, |u| {
                println!("Updated user {}", u.id);
            });
        }
        UserCommand::Delete { user_id } => {
            let keys_deleted = db.delete_user(&user_id)?;
            println!("Deleted user {user_id} ({keys_deleted} key(s) revoked)");
        }
    }
    Ok(())
}

pub(super) fn run_profile(path: &PathBuf, command: ProfileCommand) -> GatewayResult<()> {
    let db = open_db(path)?;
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
            let profile = db.create_profile(CreateProfileParams {
                name: &name,
                description: description.as_deref(),
                allowed_models: &models,
                routes: &routes,
                budget_id: budget_id.as_deref(),
                max_reasoning_effort: max_reasoning_effort.as_deref(),
                enabled,
            })?;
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
            let profiles = db.list_profiles()?;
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
            let profile = db.update_profile(UpdateProfileParams {
                profile_id: &id,
                name: name.as_deref(),
                description: description.as_ref().map(|d| Some(d.as_str())),
                allowed_models: models_update,
                routes: routes_update,
                budget_id: budget_id.as_ref().map(|b| Some(b.as_str())),
                max_reasoning_effort: max_reasoning_effort.as_ref().map(|e| Some(e.as_str())),
                enabled,
            })?;
            print_value(&profile, output, |p| {
                println!("Updated profile {} ({})", p.id, p.name);
            });
        }
        ProfileCommand::Delete { id } => {
            let cleared = db.delete_profile(&id)?;
            println!("Deleted profile {id} ({cleared} user link(s) cleared)");
        }
    }
    Ok(())
}

pub(super) fn run_budget(path: &PathBuf, command: BudgetCommand) -> GatewayResult<()> {
    let db = open_db(path)?;
    match command {
        BudgetCommand::Create {
            max_budget,
            duration_sec,
            enforce,
            output,
        } => {
            let budget = db.create_budget(max_budget, duration_sec, enforce)?;
            print_value(&budget, output, |b| {
                println!(
                    "Created budget {}  max=${:.2}  duration={}s  enforce={}",
                    b.id, b.max_budget, b.duration_sec, b.enforce
                );
            });
        }
        BudgetCommand::List { output } => {
            let budgets = db.list_budgets()?;
            print_value(&budgets, output, |budgets| {
                if budgets.is_empty() {
                    println!("No budgets.");
                    return;
                }
                for b in budgets {
                    println!(
                        "{}  max=${:.2}  duration={}s  enforce={}",
                        b.id, b.max_budget, b.duration_sec, b.enforce
                    );
                }
            });
        }
        BudgetCommand::Update {
            id,
            max_budget,
            duration_sec,
            enforce,
            output,
        } => {
            let budget = db.update_budget(&id, max_budget, duration_sec, enforce)?;
            print_value(&budget, output, |b| {
                println!(
                    "Updated budget {}  max=${:.2}  duration={}s  enforce={}",
                    b.id, b.max_budget, b.duration_sec, b.enforce
                );
            });
        }
        BudgetCommand::Delete { id } => {
            let users_cleared = db.delete_budget(&id)?;
            println!("Deleted budget {id} (cleared {users_cleared} user assignment(s))");
        }
    }
    Ok(())
}

pub(super) fn parse_route_steps(raw: &[String]) -> GatewayResult<Vec<ProfileRouteStep>> {
    raw.iter()
        .map(|step| {
            serde_json::from_str(step)
                .map_err(|err| GatewayError::bad_request(format!("invalid --route JSON: {err}")))
        })
        .collect()
}

pub(super) fn format_routes(routes: &[ProfileRouteStep]) -> String {
    if routes.is_empty() {
        return "-".into();
    }
    routes
        .iter()
        .map(|step| {
            let cap = step
                .until_usd
                .map(|amount| format!("${amount}"))
                .unwrap_or_else(|| "rest".into());
            let effort = step.reasoning_effort.as_deref().unwrap_or("-");
            format!("{} until {cap} reasoning {effort}", step.model)
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

pub(super) fn route_update<'a>(
    clear_routes: bool,
    raw: &[String],
    parsed: &'a [ProfileRouteStep],
) -> GatewayResult<Option<&'a [ProfileRouteStep]>> {
    if clear_routes && !raw.is_empty() {
        return Err(GatewayError::bad_request(
            "pass --clear-routes or --route, not both",
        ));
    }
    if clear_routes || !parsed.is_empty() {
        Ok(Some(parsed))
    } else {
        Ok(None)
    }
}
