//! Width: channels in the first convolution block (doubling with each
//! block after it), or units in each hidden layer. Wider learns more and
//! weighs more; the numbers are in [draft] in rules.toml.

use super::{is_cnn, Chosen, Rule};
use crate::model::Spec;

pub struct Width;

impl Rule for Width {
    fn name(&self) -> &'static str {
        "width"
    }
    fn applies(&self, _: &Spec, _: &Chosen) -> bool {
        true
    }
    fn meaning(&self, v: &str, chosen: &Chosen) -> String {
        if is_cnn(chosen) {
            format!("{v} channels, doubling each block")
        } else {
            format!("{v} hidden layers")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_channels_for_a_cnn() {
        let mut c = Chosen::new();
        c.insert("family".into(), "cnn".into());
        assert!(Width.meaning("wide", &c).contains("channels"));
    }
}
