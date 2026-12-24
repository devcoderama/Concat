// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Ramadhan W.

//! Concat AI: a prompt-to-edit bridge that lets any OpenAI-compatible
//! LLM (Claude via a proxy, ChatGPT, DeepSeek, Ollama, LM Studio, ...)
//! drive the Concat editor through its existing MCP tool set.
//!
//! The design is deliberately thin. All editing semantics live in
//! `concat-mcp`'s `Toolbox` and `Schemas`; this crate owns only:
//! - an LLM client that speaks OpenAI's tool-calling wire (`client`),
//! - a settings model the front end reads and writes (`config`),
//! - a runner that feeds the model's tool calls through any backend
//!   (`run`), so the same prompt works against the window's server, a
//!   headless engine, or - once the third backend lands - the open
//!   project on screen.
//!
//! Nothing in this crate decides what an edit means. A call the model
//! makes is the same `Toolbox::call` the MCP server performs for a
//! JSON-RPC line, so an edit made here means exactly what it means in
//! the window.

pub mod client;
pub mod config;
pub mod run;
pub mod translate;

pub use client::{Completion, LlmClient, ToolCall, Turn};
pub use config::LlmConfig;
pub use run::{CallRecord, MAX_TURNS, Outcome, RunResult, Runner};
