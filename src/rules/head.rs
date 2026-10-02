//! The head, for a cnn only: from feature maps to class scores, by the
//! mean of each map (global average pooling: tiny, sees the whole image) or
//! by flattening every map into one dense layer (keeps where things are,
//! weighs more).

use super::{is_cnn, Chosen, Rule};
use crate::model::Spec;

pub struct Head;

impl Rule for Head {
    fn name(&self) -> &'static str {
        "head"
    }
    fn applies(&self, _: &Spec, chosen: &Chosen) -> bool {
        is_cnn(chosen)
    }
    fn meaning(&self, v: &str, _: &Chosen) -> String {
        match v {
            "gap" => "global average pooling, then one dense layer to the classes".into(),
            _ => "the maps flattened into one dense layer to the classes".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    #[test]
    fn not_for_an_mlp() {
        let s = crate::parser::parse("recognise digits", &Config::builtin()).unwrap();
        let mut c = Chosen::new();
        c.insert("family".into(), "mlp".into());
        assert!(!Head.applies(&s, &c));
    }
}
