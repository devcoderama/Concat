// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Ramadhan W.

//! The runner: one prompt, the model's tool calls, the results fed
//! back, until it stops calling tools or the budget is spent.
//!
//! This is the "prompt to edit" loop. The model sees the project's
//! timeline compactly (the same `timeline_read` an agent gets), is told
//! what to do, and may answer with tool calls. Each call runs through
//! the [`ToolboxRunner`] on a backend we choose, its result is read
//! back into the conversation, and the model goes on. When it stops
//! calling tools, or the turn budget is spent, the conversation ends
//! and the edits are what the backend did - reversible, as the window's
//! own edits are.

use concat_mcp::{Headless, Mode, Window};

use crate::client::{Completion, LlmClient, Turn};
use crate::config::LlmConfig;
use crate::translate::ToolboxRunner;

/// How many model calls one prompt may use before giving up.
pub const MAX_TURNS: usize = 8;

/// What one `run` ends with.
pub enum RunResult {
    /// The model stopped calling tools on its own: a finished edit.
    Done(Outcome),
    /// The turn budget was spent with calls still pending.
    BudgetExceeded(Outcome),
}

/// A finished run, with the conversation it took.
pub struct Outcome {
    /// The model's final words, if it said any.
    pub text: Option<String>,
    /// How many model calls it took.
    pub turns: usize,
    /// Every tool call it made, with its name and whether it erred.
    pub calls: Vec<CallRecord>,
}

/// One tool call the model made, as the runner logged it.
pub struct CallRecord {
    /// The tool's name.
    pub name: String,
    /// The tool's arguments, as the model sent them.
    pub arguments: serde_json::Value,
    /// Whether it failed on the backend.
    pub failed: bool,
}

/// A runner over a chosen backend, one LLM, and one prompt.
pub struct Runner {
    /// The LLM the runner asks.
    client: LlmClient,
    /// The tools and backend the runner's calls go through.
    tools: ToolboxRunner,
}

impl Runner {
    /// A runner over the backend `mode` picks: the window's server when
    /// it is on, this process's own engine otherwise.
    pub fn over_mode(cfg: LlmConfig, mode: Mode) -> Result<Runner, String> {
        let backend = open_backend(mode)?;
        Ok(Runner {
            client: LlmClient::new(cfg)?,
            tools: ToolboxRunner::new(backend),
        })
    }

    /// The tools the model is offered, as `tools/list` shapes them.
    pub fn tool_list(&self) -> Vec<serde_json::Value> {
        self.tools.tool_list()
    }

    /// What this runner's backend is, for a log line.
    pub fn describe(&self) -> serde_json::Value {
        self.tools.describe()
    }

    /// One prompt, run to the end.
    pub fn run(&mut self, prompt: &str) -> Result<RunResult, String> {
        let tool_list = self.tools.tool_list();
        let mut history = vec![Turn::Prompt(prompt.to_owned())];
        let mut calls = Vec::new();
        let mut text: Option<String> = None;
        let mut turns = 0;

        for _ in 0..MAX_TURNS {
            let completion: Completion = self.client.complete(&tool_list, &history)?;
            turns += 1;

            if completion.calls.is_empty() {
                // The model stopped calling tools.
                text = completion.text.clone().filter(|t| !t.is_empty());
                history.push(Turn::Text(
                    completion.text.clone().unwrap_or_default(),
                ));
                break;
            }

            // Keep the model's own words in step with what it has seen,
            // then run each of its calls and read the result back.
            if let Some(assistant_text) = completion.text.clone().filter(|t| !t.is_empty()) {
                history.push(Turn::Text(assistant_text));
            }
            for call in &completion.calls {
                let result = self.tools.call(call);
                calls.push(CallRecord {
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                    failed: result.is_err(),
                });
                let output = result.unwrap_or_else(|error| {
                    serde_json::json!({ "error": error })
                });
                history.push(Turn::Result {
                    name: call.name.clone(),
                    output,
                });
            }
        }

        self.tools.finish();
        let outcome = Outcome {
            text,
            turns,
            calls,
        };
        if turns == MAX_TURNS {
            Ok(RunResult::BudgetExceeded(outcome))
        } else {
            Ok(RunResult::Done(outcome))
        }
    }
}

/// The backend `mode` names: the window's server when it is reachable,
/// this process's own engine otherwise.
fn open_backend(mode: Mode) -> Result<Box<dyn concat_mcp::backend::Backend>, String> {
    match mode {
        Mode::Headless => Ok(Box::new(Headless::start()?)),
        Mode::Window => Ok(Box::new(Window::find()?)),
        Mode::Auto => match Window::find() {
            Ok(window) => Ok(Box::new(window)),
            Err(why) => {
                eprintln!("concat-ai: working headless: {why}");
                Ok(Box::new(Headless::start()?))
            }
        },
    }
}
