//! The family: a convolutional network (cnn), which shares small filters
//! across the image and so learns shapes wherever they are, or a
//! multilayer perceptron (mlp), which sees every pixel at once through
//! dense layers: simpler and faster per layer, but blind to where a stroke
//! moved and heavy in weights.

use super::{Chosen, Rule};
use crate::model::Spec;

pub struct Family;

impl Rule for Family {
    fn name(&self) -> &'static str {
        "family"
    }
    fn applies(&self, _: &Spec, _: &Chosen) -> bool {
        true
    }
    fn meaning(&self, v: &str, _: &Chosen) -> String {
        match v {
            "cnn" => "a convolutional network: small shared filters, then a classifier head".into(),
            _ => "a multilayer perceptron: the image flattened, through dense layers".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    #[test]
    fn always_decided() {
        let s = crate::parser::parse("recognise digits", &Config::builtin()).unwrap();
        assert!(Family.applies(&s, &Chosen::new()));
        assert!(Family.meaning("mlp", &Chosen::new()).contains("dense"));
    }
}
