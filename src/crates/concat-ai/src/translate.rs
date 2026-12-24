// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Ramadhan W.

//! A runner that drives the model's tool calls through the `Toolbox`,
//! over a backend it owns.
//!
//! `ToolboxRunner` is the seam between the LLM's calls and the
//! `Backend` the `Runner` chooses: the window's server, this
//! process's own engine, or - once the third backend lands - the
//! window's open project. It is the same translation the MCP server
//! performs for a JSON-RPC line, only that here the caller is the
//! model, not a socket.

use std::sync::atomic::AtomicBool;

use concat_mcp::backend::Backend;
use concat_mcp::tools::{Context, Toolbox};
use serde_json::Value;

use crate::client::ToolCall;

/// A runner that hands one of the model's tool calls to the `Toolbox`,
/// over a backend it owns.
pub struct ToolboxRunner {
    /// The tools, as the `Toolbox` cuts them.
    tools: Toolbox,
    /// Where the tool calls go.
    backend: Box<dyn Backend>,
    /// Set when a run is cancelled.
    cancelled: AtomicBool,
}

impl ToolboxRunner {
    /// A runner over the given backend. The backend outlives the
    /// runner; both move into it.
    pub fn new(backend: Box<dyn Backend>) -> ToolboxRunner {
        ToolboxRunner {
            tools: Toolbox::new(),
            backend,
            cancelled: AtomicBool::new(false),
        }
    }

    /// The tools the model is offered, as `tools/list` shapes them.
    /// Feed this to every model call so it never invents a tool.
    pub fn tool_list(&self) -> Vec<Value> {
        self.tools.list()
    }

    /// Runs one of the model's tool calls. Its result is the same
    /// block the MCP server hands a JSON-RPC caller - the result's
    /// JSON, or an error that says which tool failed and why.
    pub fn call(&mut self, call: &ToolCall) -> Result<Value, String> {
        let backend = &mut *self.backend;
        let context = Context {
            backend,
            cancelled: &self.cancelled,
            progress: None,
        };
        let outcome = self
            .tools
            .call(&call.name, call.arguments.clone(), context)
            .ok_or_else(|| format!("`{}` is not a tool the editor serves", call.name))?;
        if outcome.is_error {
            let message = outcome
                .content
                .iter()
                .find_map(|block| block.get("text").and_then(|text| text.as_str()))
                .unwrap_or("the tool failed");
            return Err(message.to_owned());
        }
        Ok(outcome.structured.unwrap_or_else(|| {
            Value::String(
                outcome
                    .content
                    .iter()
                    .find_map(|block| block.get("text").and_then(|text| text.as_str()))
                    .unwrap_or_default()
                    .to_owned(),
            )
        }))
    }

    /// Cancels every in-flight export and stops the backend.
    pub fn finish(&mut self) {
        self.backend.finish()
    }

    /// What this runner's backend is, for a log line.
    pub fn describe(&self) -> Value {
        self.backend.describe()
    }
}
