//! Downsampling, for a cnn only: halve the feature maps after each block
//! with a 2x2 max pool (keeps the strongest response, a little more
//! accurate) or by striding the block's convolution by 2 (a quarter of the
//! work, no extra layer).

use super::{is_cnn, Chosen, Rule};
use crate::model::Spec;

pub struct Downsample;

impl Rule for Downsample {
    fn name(&self) -> &'static str {
        "downsample"
    }
    fn applies(&self, _: &Spec, chosen: &Chosen) -> bool {
        is_cnn(chosen)
    }
    fn meaning(&self, v: &str, _: &Chosen) -> String {
        match v {
            "maxpool" => "a 2x2 max pool after each block".into(),
            "none" => "nothing halved: every block at full size (the answer is per node)".into(),
            _ => "each block's convolution strided by 2".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    #[test]
    fn only_for_a_cnn() {
        let s = crate::parser::parse("recognise digits", &Config::builtin()).unwrap();
        let mut c = Chosen::new();
        c.insert("family".into(), "mlp".into());
        assert!(!Downsample.applies(&s, &c));
        c.insert("family".into(), "cnn".into());
        assert!(Downsample.applies(&s, &c));
    }
}
