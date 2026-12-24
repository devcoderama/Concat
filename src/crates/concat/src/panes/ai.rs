// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah and Concat contributors

//! The AI panel: a prompt to the editor. One line - "trim the first ten
//! seconds, title it 'Trip', export 1080p" - is handed to the model the
//! settings chose, and the model's tool calls are run on the editor's
//! own engine, one at a time, the way the editor's own sheets do it: the
//! call runs on a worker, and the result comes back on the UI thread as
//! one message.
//!
//! The model is not the panel's: the endpoint, the model, the key and the
//! budget live in the settings' [`crate::prefs::AiPrefs`], saved where the
//! rest of the settings are kept. The panel only asks for them when a
//! prompt is sent.

use concat_ai::{CallRecord, LlmConfig, Outcome, Runner, RunResult};
use concat_mcp::Mode;

use crate::prefs::AiPrefs;
use crate::ui::AiSheetData;

/// Everything that can happen to the panel.
#[derive(Clone, Debug)]
pub enum AiMsg {
    /// The settings' endpoint, model, key or budget changed.
    Settings(AiPrefs),
    /// A prompt was typed and its button pressed: it goes to the model,
    /// and the model's calls go to the editor.
    Run(String),
    /// The worker that ran a prompt is done: its record.
    RunDone(Report),
    /// The panel was asked to show itself or hide itself.
    Toggle,
    /// The panel was closed: hide it, and leave the tray button's toggle
    /// alone (a close must not open it back).
    Close,
}

/// What a run hands the panel, to be said on the UI thread.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// The model's final words, if it said any.
    pub text: Option<String>,
    /// How many model calls it took.
    pub turns: usize,
    /// Every tool call it made, with its name, and whether it took.
    pub calls: Vec<Call>,
    /// The turn budget was spent with calls still pending.
    pub budget: bool,
}

/// One tool call the model made, flattened for the transcript.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    /// The tool's name.
    pub name: String,
    /// The tool's arguments, as the model sent them.
    pub arguments: String,
    /// Whether it failed on the backend.
    pub failed: bool,
}

impl Report {
    /// What the panel says, one line: the outcome, and how far it got.
    pub fn summary(&self) -> String {
        if self.budget {
            return "the model ran out of turns with edits still pending".to_owned();
        }
        match &self.text {
            Some(text) => text.clone(),
            None => format!(
                "done in {} call{}: {} edit{}",
                self.turns,
                if self.turns == 1 { "" } else { "s" },
                self.calls.len(),
                if self.calls.len() == 1 { "" } else { "s" }
            ),
        }
    }

    /// The run's record, line by line: each call, and whether it took.
    pub fn transcript(&self) -> String {
        let mut text = String::new();
        for call in &self.calls {
            let state = if call.failed { "failed" } else { "took" };
            text.push_str(&format!(
                "- {} ({}): {}\n",
                call.name, state, call.arguments
            ));
        }
        if let Some(words) = &self.text {
            text.push_str(&format!("---\n{words}\n"));
        }
        text.push_str(&format!("---\n{}", self.summary()));
        text
    }
}

/// Flatten `concat_ai`'s record into the panel's own: the transcript's
/// lines are strings, and the runner's `Value` arguments are shown as
/// compact JSON.
fn flatten(outcome: &Outcome) -> Report {
    Report {
        text: outcome.text.clone(),
        turns: outcome.turns,
        budget: false,
        calls: outcome
            .calls
            .iter()
            .map(|record: &CallRecord| Call {
                name: record.name.clone(),
                arguments: serde_json::to_string(&record.arguments)
                    .unwrap_or_else(|_| record.arguments.to_string()),
                failed: record.failed,
            })
            .collect(),
    }
}

/// The panel: one prompt field, one settings' worth of a model, and the
/// record of the last run. No project of its own - it drives the one that
/// is open.
#[derive(Clone, Debug)]
pub struct AiPane {
    /// Whether the sheet is up. The tray button flips it.
    pub open: bool,
    /// The last prompt, kept where it was typed.
    pub prompt: String,
    /// A run is on the worker, and its button is off.
    pub running: bool,
    /// The last run, or none yet.
    pub last: Option<Report>,
}

impl Default for AiPane {
    fn default() -> Self {
        Self {
            open: false,
            prompt: String::new(),
            running: false,
            last: None,
        }
    }
}

impl AiPane {
    /// The pane's response to one of its messages.
    pub fn update(&mut self, msg: AiMsg, studio: &mut crate::studio::Studio) {
        match msg {
            AiMsg::Settings(prefs) => {
                studio.prefs.ai = prefs;
            }
            AiMsg::Toggle => {
                self.open = !self.open;
            }
            AiMsg::Close => {
                self.open = false;
            }
            AiMsg::Run(prompt) => {
                self.prompt = prompt.clone();
                let cfg = studio.prefs.ai.to_config();
                let work = move || run(cfg, prompt).map_err(|err| err.to_string());
                let _ = crate::host::spawn_long(work, |studio, _, _, result| {
                    match result {
                        Ok(report) => {
                            studio.ai = studio.ai.clone().finished(report);
                        }
                        Err(err) => {
                            let report = Report {
                                text: Some(format!("failed: {err}")),
                                turns: 0,
                                calls: Vec::new(),
                                budget: false,
                            };
                            studio.ai = studio.ai.clone().finished(report);
                        }
                    }
                });
                self.running = true;
                self.last = None;
            }
            AiMsg::RunDone(report) => {
                self.running = false;
                self.last = Some(report);
            }
        }
    }
}

impl AiPane {
    /// The worker is done with a run: its record, and the button back on.
    pub fn finished(mut self, report: Report) -> Self {
        self.running = false;
        self.last = Some(report);
        self
    }
}

impl AiPane {
    /// What the panel's sheet is drawn from, one `data()` call.
    pub fn data(&self, prefs: &crate::prefs::Preferences) -> AiSheetData {
        let note = self
            .last
            .as_ref()
            .map(Report::transcript)
            .unwrap_or_else(|| {
                "Set the endpoint, model and key in Settings › AI, then type a prompt.".to_owned()
            });
        AiSheetData {
            open: self.open,
            prompt: self.prompt.clone().into(),
            running: self.running,
            note: note.into(),
            endpoint: prefs.ai.endpoint.clone().into(),
            model: prefs.ai.model.clone().into(),
            api_key: prefs.ai.api_key.clone().into(),
            max_tokens: prefs.ai.max_tokens.to_string().into(),
        }
    }
}

/// Run a prompt: the panel's one worker. The model's calls are run on the
/// editor's own engine, one at a time, and what they answered is kept.
///
/// This is the long call: it blocks on the model, so it runs where
/// [`crate::host::spawn_long`] puts it, and its result comes back as one
/// [`AiMsg::RunDone`].
pub fn run(cfg: LlmConfig, prompt: String) -> Result<Report, String> {
    let mut runner =
        Runner::over_mode(cfg, Mode::Headless).map_err(|why| format!("the editor could not start: {why}"))?;

    let result = runner.run(&prompt).map_err(|why| format!("the model did not answer: {why}"))?;
    let (outcome, budget) = match result {
        RunResult::Done(outcome) => (outcome, false),
        RunResult::BudgetExceeded(outcome) => (outcome, true),
    };
    let mut report = flatten(&outcome);
    report.budget = budget;
    Ok(report)
}
