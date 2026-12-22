//! Connect MCP servers from [`McpServersFile`] configuration.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use chrono::Utc;
use futures_util::future::join_all;

use crate::tools::ToolRegistry;

use super::config::{
    McpAuthKind, McpServerEntry, McpServerStatus, McpServersFile, McpToolPolicy, enabled_servers,
    record_server_status, resolve_headers,
};
use super::{McpError, McpHttpConfig, McpSession};

pub struct McpConnections {
    pub sessions: Vec<Arc<McpSession>>,
    pub tool_count: usize,
    pub registered_names: Vec<String>,
}

pub struct McpConnectSummary {
    pub sessions: Vec<Arc<McpSession>>,
    pub connected_ids: Vec<String>,
    /// All tool names registered in both registries during this connect.
    pub registered_tool_names: Vec<String>,
}

pub struct McpConnectOptions<'a> {
    pub config: &'a McpServersFile,
    pub full_registry: &'a ToolRegistry,
    pub readonly_registry: &'a ToolRegistry,
    pub status_path: Option<&'a Path>,
}

pub async fn connect_enabled_servers(options: McpConnectOptions<'_>) -> McpConnectSummary {
    let mut sessions = Vec::new();
    let mut connected_ids = Vec::new();
    let mut registered_tool_names = Vec::new();

    let servers = enabled_servers(options.config);
    let results = join_all(servers.into_iter().map(|server| async move {
        let res = connect_server(&server, options.full_registry, options.readonly_registry).await;
        (server.id, res)
    }))
    .await;

    let mut status_updates: Vec<(String, McpServerStatus)> = Vec::new();
    for (server_id, res) in results {
        match res {
            Ok(conn) => {
                if options.status_path.is_some() {
                    status_updates.push((
                        server_id.clone(),
                        McpServerStatus {
                            last_connect_at: Some(Utc::now().to_rfc3339()),
                            last_connect_ok: Some(true),
                            last_connect_message: Some(format!("{} tools", conn.tool_count)),
                            last_error: None,
                        },
                    ));
                }
                connected_ids.push(server_id);
                sessions.extend(conn.sessions);
                registered_tool_names.extend(conn.registered_names);
            }
            Err(e) => {
                if options.status_path.is_some() {
                    status_updates.push((
                        server_id,
                        McpServerStatus {
                            last_connect_at: Some(Utc::now().to_rfc3339()),
                            last_connect_ok: Some(false),
                            last_connect_message: None,
                            last_error: Some(e.to_string()),
                        },
                    ));
                }
            }
        }
    }

    if let Some(path) = options.status_path
        && !status_updates.is_empty()
    {
        let path = path.to_path_buf();
        let _ = tokio::task::spawn_blocking(move || {
            for (server_id, status) in status_updates {
                let _ = record_server_status(&path, &server_id, &status);
            }
        })
        .await;
    }

    McpConnectSummary {
        sessions,
        connected_ids,
        registered_tool_names,
    }
}

async fn connect_server(
    server: &McpServerEntry,
    full_registry: &ToolRegistry,
    readonly_registry: &ToolRegistry,
) -> Result<McpConnections, McpError> {
    let custom_headers = resolve_headers(&server.headers);
    let auth_header = resolve_auth_header(server)?;

    let session = McpSession::connect_http(McpHttpConfig {
        url: server.url.clone(),
        label: Some(server.id.clone()),
        auth_header,
        custom_headers,
    })
    .await?;

    let prefix = server.id.as_str();
    let tools = session.list_tools().await?;
    let registered_names = if server.tools.uses_split_registration() {
        register_split_tools(
            &session,
            full_registry,
            readonly_registry,
            prefix,
            &server.tools,
            &tools,
        )
        .await?
    } else {
        let mut names = session
            .register_tools_from_list(readonly_registry, Some(prefix), &tools, |_| true)
            .await?;
        let full_names = session
            .register_tools_from_list(full_registry, Some(prefix), &tools, |_| true)
            .await?;
        let mut seen: HashSet<String> = names.iter().cloned().collect();
        for n in full_names {
            if seen.insert(n.clone()) {
                names.push(n);
            }
        }
        names
    };

    Ok(McpConnections {
        sessions: vec![session],
        tool_count: registered_names.len(),
        registered_names,
    })
}

fn resolve_auth_header(server: &McpServerEntry) -> Result<Option<String>, McpError> {
    match server.auth {
        McpAuthKind::None => Ok(None),
        McpAuthKind::BearerEnv => Ok(server
            .bearer_env_var
            .as_deref()
            .and_then(|var| std::env::var(var).ok())
            .filter(|s| !s.is_empty())),
    }
}

async fn register_split_tools(
    session: &Arc<McpSession>,
    full_registry: &ToolRegistry,
    readonly_registry: &ToolRegistry,
    prefix: &str,
    tools_policy: &McpToolPolicy,
    tools: &[rmcp::model::Tool],
) -> Result<Vec<String>, McpError> {
    let readonly_set: HashSet<&str> = tools_policy.readonly.iter().map(String::as_str).collect();
    let write_set: HashSet<&str> = tools_policy.write.iter().map(String::as_str).collect();

    let mut all_names = session
        .register_tools_from_list(readonly_registry, Some(prefix), tools, |name| {
            readonly_set.contains(name)
        })
        .await?;

    let full_names = session
        .register_tools_from_list(full_registry, Some(prefix), tools, |name| {
            write_set.contains(name) || readonly_set.contains(name)
        })
        .await?;

    let mut seen: HashSet<String> = all_names.iter().cloned().collect();
    for n in full_names {
        if seen.insert(n.clone()) {
            all_names.push(n);
        }
    }

    Ok(all_names)
}
