// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Ramadhan W.

//! LLM settings: one endpoint, one model, one key, one budget.
//!
//! Everything is a single struct so the front end can read and write it
//! from one place. The endpoint is OpenAI-compatible - the shape
//! Claude, ChatGPT, DeepSeek, Groq, Grokking, Ollama, LM Studio and
//! most of the rest all share.

use serde::{Deserialize, Serialize};

/// One OpenAI-compatible endpoint, model, and key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LlmConfig {
    /// The endpoint's root URL, no trailing slash:
    /// `https://api.openai.com/v1`, `https://api.deepseek.com/v1`,
    /// `http://localhost:11434/v1` (Ollama), `http://localhost:1234/v1`
    /// (LM Studio). The client appends `/chat/completions` to it.
    pub endpoint: String,
    /// The model the endpoint serves.
    pub model: String,
    /// The bearer token the endpoint wants. Empty for local endpoints
    /// that check nothing.
    pub api_key: String,
    /// The most tokens one call may use.
    pub max_tokens: u32,
    /// Whether the answer should stay on the machine: true for a local
    /// endpoint the user runs next door. False for a cloud endpoint.
    #[serde(default)]
    pub local: bool,
}

impl Default for LlmConfig {
    fn default() -> Self {
        LlmConfig {
            endpoint: "https://api.openai.com/v1".to_owned(),
            model: "gpt-4o-mini".to_owned(),
            api_key: String::new(),
            max_tokens: 4096,
            local: false,
        }
    }
}

impl LlmConfig {
    /// What the settings page shows beside the switch: the model, and
    /// whether it stays on this machine.
    pub fn describe(&self) -> String {
        if self.local {
            format!("{} (local)", self.model)
        } else {
            self.model.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_default_config_is_readable() {
        let cfg = LlmConfig::default();
        assert_eq!(cfg.describe(), "gpt-4o-mini");
    }

    #[test]
    fn a_local_config_says_so() {
        let mut cfg = LlmConfig {
            local: true,
            ..Default::default()
        };
        cfg.model = "llama3".to_owned();
        assert_eq!(cfg.describe(), "llama3 (local)");
    }
}
