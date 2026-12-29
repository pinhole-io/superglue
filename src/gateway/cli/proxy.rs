use super::key::{open_db, print_value, require_master_key};
use super::*;

pub(super) fn run_proxy(db_args: &DbArgs, command: ProxyCommand) -> GatewayResult<()> {
    let db = open_db(&db_args.db)?;
    match command {
        ProxyCommand::Create {
            slug,
            base_url,
            label,
            api_key,
            enabled,
            output,
        } => {
            let master = require_master_key(db_args)?;
            let record = crate::gateway::proxy_provider::create_proxy_provider(
                &db,
                &master,
                crate::gateway::proxy_provider::ProxyProviderInput {
                    slug,
                    label,
                    base_url,
                    api_key,
                    enabled,
                },
            )?;
            print_proxy(&record, output, "Created");
        }
        ProxyCommand::List { output } => {
            let rows = db.list_proxy_providers()?;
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
            let master = require_master_key(db_args)?;
            let api_key = if clear_api_key {
                Some(String::new())
            } else {
                api_key
            };
            let record = crate::gateway::proxy_provider::update_proxy_provider(
                &db,
                &master,
                &slug,
                crate::gateway::proxy_provider::ProxyProviderChanges {
                    label,
                    base_url,
                    enabled,
                    api_key,
                },
            )?;
            print_proxy(&record, output, "Updated");
        }
        ProxyCommand::Delete { slug } => {
            let _master = require_master_key(db_args)?;
            let deleted = crate::gateway::proxy_provider::delete_proxy_provider(&db, &slug)?;
            println!("Deleted proxy provider {deleted}");
        }
    }
    Ok(())
}

pub(super) fn print_proxy(
    record: &crate::gateway::db::ProxyProviderRecord,
    format: OutputFormat,
    verb: &str,
) {
    print_value(record, format, |record| {
        println!("{verb} proxy provider {}", record.slug);
        println!("  label: {}", record.label);
        println!("  base_url: {}", record.base_url);
        println!("  key: {}", record.key_suffix.as_deref().unwrap_or("-"));
        println!("  enabled: {}", record.enabled);
    });
}
