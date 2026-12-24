// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Ramadhan W.

//! `concat-ai`: prompt to edit, on the command line.
//!
//! Reads an LLM config from `CONCAT_AI_*` env vars, picks the backend
//! from the mode word (or `CONCAT_AI_MODE`), and runs one prompt. The
//! same path the app's panel will take: one prompt, the model's tool
//! calls, their results read back, until it stops.

use std::process::ExitCode;

use concat_ai::{LlmConfig, Runner, RunResult};
use concat_mcp::Mode;
fn main() -> ExitCode {
    let prompt = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: concat-ai <prompt>");
        eprintln!("reads: CONCAT_AI_ENDPOINT, CONCAT_AI_MODEL, CONCAT_AI_API_KEY");
        eprintln!("  optional: CONCAT_AI_MODE (auto|window|headless), CONCAT_AI_MAX_TOKENS");
        std::process::exit(2);
    });

    let cfg = LlmConfig {
        endpoint: std::env::var("CONCAT_AI_ENDPOINT")
            .unwrap_or_else(|_| "https://api.openai.com/v1".to_owned()),
        model: std::env::var("CONCAT_AI_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_owned()),
        api_key: std::env::var("CONCAT_AI_API_KEY").unwrap_or_default(),
        max_tokens: std::env::var("CONCAT_AI_MAX_TOKENS")
            .ok()
            .and_then(|word| word.parse().ok())
            .unwrap_or(4096),
        local: std::env::var("CONCAT_AI_LOCAL")
            .is_ok_and(|word| word == "1" || word.to_ascii_lowercase() == "true"),
    };
    let mode = Mode::parse(
        &std::env::var("CONCAT_AI_MODE").unwrap_or_else(|_| "auto".to_owned()),
    )
    .unwrap_or(Mode::Auto);

    let mut runner = match Runner::over_mode(cfg, mode) {
        Ok(runner) => runner,
        Err(error) => {
            eprintln!("concat-ai: {error}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("concat-ai: backend {}", runner.describe());

    let result = match runner.run(&prompt) {
        Ok(result) => result,
        Err(error) => {
            eprintln!("concat-ai: {error}");
            return ExitCode::FAILURE;
        }
    };
    match result {
        RunResult::Done(outcome) => report(&outcome),
        RunResult::BudgetExceeded(outcome) => {
            eprintln!("concat-ai: the turn budget was spent; the model was still calling tools");
            report(&outcome);
        }
    }
    ExitCode::SUCCESS
}

fn report(outcome: &concat_ai::Outcome) {
    for call in &outcome.calls {
        let status = if call.failed { "failed" } else { "ok" };
        eprintln!(
            "  [{status}] {} {}",
            call.name,
            serde_json::to_string(&call.arguments).unwrap_or_default()
        );
    }
    if let Some(text) = &outcome.text {
        println!("{text}");
    }
}
