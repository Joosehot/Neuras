//! Convolutions per block, for a cnn only: one, or two in a row at the
//! same size before the maps are halved. Two see more at each resolution
//! (two 3x3 layers see 5x5) and add a nonlinearity between, as VGG does,
//! for more parameters and work.

use super::{is_cnn, Chosen, Rule};
use crate::model::Spec;

pub struct Block;

impl Rule for Block {
    fn name(&self) -> &'static str {
        "block"
    }
    fn applies(&self, _: &Spec, chosen: &Chosen) -> bool {
        is_cnn(chosen)
    }
    fn meaning(&self, v: &str, _: &Chosen) -> String {
        match v {
            "double" => "two convolutions per block before it halves".into(),
            _ => "one convolution per block".into(),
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
        assert!(!Block.applies(&s, &c));
        c.insert("family".into(), "cnn".into());
        assert!(Block.applies(&s, &c));
    }
}
