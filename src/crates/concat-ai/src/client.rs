// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Ramadhan W.

//! LLM client: the OpenAI tool-calling wire.
//!
//! One POST to `/chat/completions`, the model's `tools` list straight
//! from the `Toolbox`, its tool calls translated and handed to the
//! runner. `LlmClient` knows how to build that request, read the
//! reply, and stop when the model stops calling tools.
//!
//! The HTTP layer is `ureq 2`, the same client `concat-host` already
//! fetches models and updates with - nothing new is pulled into the tree.

use std::time::Duration;

use serde_json::{Value, json};

use crate::config::LlmConfig;

/// How long one model call may take before giving up.
pub const CALL_TIMEOUT: Duration = Duration::from_secs(120);

/// One turn in a tool-calling conversation.
#[derive(Debug, Clone)]
pub enum Turn {
    /// The user's ask.
    Prompt(String),
    /// A tool the model asked to run, with what it got back.
    Result {
        /// The tool's name.
        name: String,
        /// The tool's result, as JSON.
        output: Value,
    },
    /// The model's text, if it said anything before calling a tool.
    Text(String),
}

/// What one `chat.completions` call may return.
pub struct Completion {
    /// The text the model said, if anything.
    pub text: Option<String>,
    /// The tools the model asked to run, in order.
    pub calls: Vec<ToolCall>,
}

/// One tool the model asked to run, with its JSON arguments.
#[derive(Debug, Clone)]
pub struct ToolCall {
    /// The tool's stable name, as it appears in the `Toolbox` list.
    pub name: String,
    /// The tool's arguments, decoded.
    pub arguments: Value,
}

/// A client that talks to one OpenAI-compatible endpoint.
pub struct LlmClient {
    /// The settings the client was built with.
    cfg: LlmConfig,
    /// The HTTP agent that carries one call at a time.
    agent: ureq::Agent,
}

impl LlmClient {
    /// A client over the given endpoint, model, and key.
    pub fn new(cfg: LlmConfig) -> Result<Self, String> {
        let agent = ureq::AgentBuilder::new().timeout(CALL_TIMEOUT).build();
        Ok(LlmClient { cfg, agent })
    }

    /// The model the client is pointing at.
    pub fn model(&self) -> &str {
        &self.cfg.model
    }

    /// One call: the model's next move given the whole conversation.
    ///
    /// The caller passes the full tool list (the `Toolbox`'s `list()`)
    /// on every call - some providers re-resolve it, so we do not cache
    /// it here.
    pub fn complete(&self, tools: &[Value], history: &[Turn]) -> Result<Completion, String> {
        let url = format!(
            "{}/chat/completions",
            self.cfg.endpoint.trim_end_matches('/')
        );
        let body = self.build_request(tools, history);
        let reply = self.post_json(&url, &body)?;
        self.parse_reply(&reply)
    }

    /// The JSON a `chat.completions` request carries.
    fn build_request(&self, tools: &[Value], history: &[Turn]) -> Value {
        let mut messages: Vec<Value> = Vec::with_capacity(history.len() + 1);
        messages.push(json!({
            "role": "system",
            "content": "You are driving a video editor. Call the tools; never invent tool names or arguments outside their schemas. Times are in seconds; keyframe positions are fractions of their clip (0 to 1); sizes and offsets are fractions of the frame."
        }));
        for turn in history {
            match turn {
                Turn::Prompt(text) => messages.push(json!({
                    "role": "user",
                    "content": text
                })),
                Turn::Text(text) => messages.push(json!({
                    "role": "assistant",
                    "content": text
                })),
                Turn::Result { name, output } => {
                    messages.push(json!({
                        "role": "user",
                        "content": format!("Result of `{name}`:\n{output}")
                    }));
                }
            }
        }
        json!({
            "model": self.cfg.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": self.cfg.max_tokens
        })
    }

    /// The reply a `chat.completions` call hands back, as JSON.
    fn parse_reply(&self, reply: &Value) -> Result<Completion, String> {
        let message = reply
            .get("choices")
            .and_then(|choices| choices.get(0))
            .and_then(|choice| choice.get("message"))
            .ok_or("the reply carried no choices")?;
        let text = message
            .get("content")
            .and_then(|content| content.as_str())
            .map(ToOwned::to_owned);
        let calls: Vec<ToolCall> = message
            .get("tool_calls")
            .and_then(|tool_calls| tool_calls.as_array())
            .map(|array| {
                array
                    .iter()
                    .filter_map(|call| {
                        let function = call.get("function")?;
                        let name = function.get("name")?.as_str()?.to_owned();
                        let raw_arguments = function
                            .get("arguments")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let arguments =
                            serde_json::from_str::<Value>(raw_arguments).unwrap_or(Value::Null);
                        Some(ToolCall { name, arguments })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(Completion { text, calls })
    }

    /// A POST to `url` with `body` as JSON, the reply decoded.
    fn post_json(&self, url: &str, body: &Value) -> Result<Value, String> {
        let request = self
            .agent
            .post(url)
            .set("Authorization", &format!("Bearer {}", self.cfg.api_key))
            .set("User-Agent", "concat-ai");
        let response = request
            .send_json(body.clone())
            .map_err(|error| format!("the LLM call failed: {error}"))?;
        let text = response
            .into_string()
            .map_err(|error| format!("the LLM reply did not read: {error}"))?;
        let value: Value = serde_json::from_str(&text)
            .map_err(|error| format!("the LLM reply is not JSON: {error}"))?;
        Ok(value)
    }
}
