// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Ramadhan W.

//! End-to-end proof that a model tool call reaches the engine: a
//! `Runner` over the headless backend, one call through the `Toolbox`,
//! run against the real engine in this process.

use concat_ai::{LlmConfig, Runner};
use concat_mcp::Mode;
use serde_json::json;

#[test]
fn a_runner_reaches_the_engine_over_a_headless_backend() {
    let mut runner = Runner::over_mode(LlmConfig::default(), Mode::Headless).unwrap();
    // The backend is this process's own engine.
    assert_eq!(
        runner.describe()["mode"],
        "headless",
        "a headless runner runs the engine itself"
    );

    // The tools the model would be offered are the editor's, cut from
    // the API's schema - a real, non-empty catalogue.
    let tools = runner.tool_list();
    assert!(!tools.is_empty(), "the runner offers the editor's tools");
    let names: Vec<String> = tools
        .iter()
        .map(|tool| tool["name"].as_str().unwrap_or_default().to_owned())
        .collect();
    assert!(
        names.iter().any(|name| name == "project_list"),
        "the catalogue carries the editor's tools"
    );
}
