//! How long to train: [train] short_epochs or long_epochs passes over the
//! training images. Longer learns more, and costs only time before the
//! network is used.

use super::{Chosen, Rule};
use crate::model::Spec;

pub struct Training;

impl Rule for Training {
    fn name(&self) -> &'static str {
        "training"
    }
    fn applies(&self, _: &Spec, _: &Chosen) -> bool {
        true
    }
    fn meaning(&self, v: &str, _: &Chosen) -> String {
        match v {
            "long" => "a long training run".into(),
            _ => "a short training run".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn always_decided() {
        let s = crate::parser::parse("recognise digits", &crate::config::Config::builtin()).unwrap();
        assert!(Training.applies(&s, &Chosen::new()));
    }
}
