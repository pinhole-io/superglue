use super::key::print_value;
use super::*;

pub(super) async fn run_budget_remote(
    db_args: &DbArgs,
    command: BudgetCommand,
) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        BudgetCommand::Create {
            max_budget,
            duration_sec,
            enforce,
            output,
        } => {
            let budget = client
                .create_budget(max_budget, duration_sec, enforce)
                .await?;
            print_value(&budget, output, |b| {
                println!(
                    "Created budget {}  max=${:.2}  duration={}s  enforce={}",
                    b.id, b.max_budget, b.duration_sec, b.enforce
                );
            });
        }
        BudgetCommand::List { output } => {
            let budgets = client.list_budgets().await?;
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
            let budget = client
                .update_budget(&id, max_budget, duration_sec, enforce)
                .await?;
            print_value(&budget, output, |b| {
                println!(
                    "Updated budget {}  max=${:.2}  duration={}s  enforce={}",
                    b.id, b.max_budget, b.duration_sec, b.enforce
                );
            });
        }
        BudgetCommand::Delete { id } => {
            let result = client.delete_budget(&id).await?;
            print_value(&result, OutputFormat::Pretty, |r| {
                let users_cleared = r.get("users_cleared").and_then(|v| v.as_u64()).unwrap_or(0);
                println!("Deleted budget {id} (cleared {users_cleared} user assignment(s))");
            });
        }
    }
    Ok(())
}

pub(super) async fn run_usage_remote(db_args: &DbArgs, command: UsageCommand) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        UsageCommand::List {
            user_id,
            key_id,
            limit,
            output,
        } => {
            let logs = client
                .list_usage(user_id.as_deref(), key_id.as_deref(), limit)
                .await?;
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
            let result = client.prune_zero_cost_usage().await?;
            print_value(&result, output, |v| {
                let deleted = v["deleted"].as_u64().unwrap_or(0);
                println!("Deleted {deleted} zero-cost usage row(s).");
            });
        }
    }
    Ok(())
}
