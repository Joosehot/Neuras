//! Depth: how many convolution blocks (cnn) or hidden layers (mlp). Each
//! cnn block halves the feature maps and doubles the channels, so depth also
//! sets how far each output sees and how small the maps get.

use super::{is_cnn, Chosen, Rule};
use crate::model::Spec;

pub struct Depth;

pub fn count(v: &str) -> usize {
    match v {
        "one" => 1,
        "two" => 2,
        _ => 3,
    }
}

impl Rule for Depth {
    fn name(&self) -> &'static str {
        "depth"
    }
    fn applies(&self, _: &Spec, _: &Chosen) -> bool {
        true
    }
    fn meaning(&self, v: &str, chosen: &Chosen) -> String {
        let n = count(v);
        if is_cnn(chosen) {
            format!("{n} convolution block{}, each halving the maps", if n > 1 { "s" } else { "" })
        } else {
            format!("{n} hidden layer{}", if n > 1 { "s" } else { "" })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_blocks_or_layers() {
        let mut c = Chosen::new();
        c.insert("family".into(), "cnn".into());
        assert!(Depth.meaning("two", &c).contains("2 convolution blocks"));
        c.insert("family".into(), "mlp".into());
        assert!(Depth.meaning("one", &c).contains("1 hidden layer"));
    }
}
