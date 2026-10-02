//! The design rules: one decision per file. Each says when it applies and
//! what each of its variants means; the numbers that score the variants
//! live in rules.toml.

pub mod augment;
pub mod block;
pub mod depth;
pub mod downsample;
pub mod family;
pub mod head;
pub mod schedule;
pub mod training;
pub mod width;

use crate::model::Spec;
use std::collections::BTreeMap;

/// The choices made so far: decision -> variant.
pub type Chosen = BTreeMap<String, String>;

pub trait Rule {
    fn name(&self) -> &'static str;
    /// Whether this decision is made at all, given the choices before it.
    fn applies(&self, spec: &Spec, chosen: &Chosen) -> bool;
    /// What a variant does, in a sentence.
    fn meaning(&self, variant: &str, chosen: &Chosen) -> String;
}

/// The rules in the order the search makes them.
pub fn all() -> Vec<Box<dyn Rule>> {
    vec![
        Box::new(family::Family),
        Box::new(depth::Depth),
        Box::new(width::Width),
        Box::new(block::Block),
        Box::new(downsample::Downsample),
        Box::new(head::Head),
        Box::new(augment::Augment),
        Box::new(schedule::Schedule),
        Box::new(training::Training),
    ]
}

pub fn is_cnn(chosen: &Chosen) -> bool {
    chosen.get("family").is_some_and(|f| f == "cnn")
}
