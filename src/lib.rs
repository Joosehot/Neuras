//! Neuras: a sentence in, a neural network design out, explained layer by
//! layer, checked shape by shape, and proved by training it.
//!
//! sentence -> lexicon (tokens) -> parser (task, budgets, goals, pins) ->
//! search (beam over the design rules, finalists drafted and checked) ->
//! report, PyTorch code, and on request training on the task in plain Rust
//! with the test accuracy set against the design's promise. No model in
//! the loop: the same sentence and rules.toml always give the same design
//! and, trained, the same weights.

pub mod checks;
pub mod codegen;
pub mod config;
pub mod draft;
pub mod lexicon;
pub mod model;
pub mod parser;
pub mod report;
pub mod rules;
pub mod search;
pub mod tournament;
pub mod train;

use config::Config;
use model::Spec;
use search::Outcome;

pub struct Design {
    pub spec: Spec,
    pub outcome: Outcome,
    pub title: String,
    /// the test accuracy it should reach at least
    pub promise: f64,
    pub plan: train::Plan,
}

pub fn design(sentence: &str, cfg: &Config) -> Result<Design, Vec<String>> {
    let spec = parser::parse(sentence, cfg)?;
    let outcome = search::search(&spec, cfg)?;
    let family = outcome.winner.chosen["family"].clone();
    let params = outcome.winner.net.as_ref().map_or(0, |n| n.params);
    let plan = train::Plan::from(&outcome.winner.chosen, cfg);
    let promise = cfg.promise(&spec.dataset, &family, params, &outcome.winner.chosen);
    let title = cfg.datasets[&spec.dataset].title.clone();
    Ok(Design { spec, outcome, title, promise, plan })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sentence_gives_a_checked_design_and_a_report() {
        let cfg = Config::builtin();
        let d = design("make a small fast network that recognises handwritten digits, under 50k parameters", &cfg).unwrap();
        let text = report::design(&d);
        assert!(text.contains("checks:"));
        assert!(d.outcome.winner.net.as_ref().unwrap().params <= 50_000);
        // the same sentence, the same report
        assert_eq!(text, report::design(&design("make a small fast network that recognises handwritten digits, under 50k parameters", &cfg).unwrap()));
    }
}
