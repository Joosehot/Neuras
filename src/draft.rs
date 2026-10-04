//! Choices to layers. A cnn: blocks of convolution and relu, each halving
//! the maps (a pool after, or a strided convolution) and doubling the
//! channels, then the head. An mlp: flatten, hidden dense layers with relu,
//! then a dense layer to the classes.

use crate::config::Config;
use crate::model::{Layer, Net, Shape, Spec};
use crate::rules::{depth, is_cnn, Chosen};

pub fn draft(spec: &Spec, chosen: &Chosen, cfg: &Config) -> Result<Net, String> {
    let input = Shape::Maps { c: spec.channels, h: spec.height, w: spec.width };
    let n = depth::count(chosen.get("depth").map_or("one", |s| s));
    let width = chosen.get("width").map_or("medium", |s| s.as_str());
    let mut layers = Vec::new();
    if is_cnn(chosen) {
        let base = cfg.draft.cnn_channels[width];
        let k = cfg.draft.kernel;
        let strided = chosen.get("downsample").is_some_and(|d| d == "strided");
        let full = chosen.get("downsample").is_some_and(|d| d == "none");
        let double = chosen.get("block").is_some_and(|b| b == "double");
        for b in 0..n {
            let out = base << b;
            // a double block sees twice at full size, then halves
            if double {
                layers.push(Layer::Conv { out, k, stride: 1 });
                layers.push(Layer::Relu);
            }
            layers.push(Layer::Conv { out, k, stride: if strided { 2 } else { 1 } });
            layers.push(Layer::Relu);
            if !strided && !full {
                layers.push(Layer::MaxPool);
            }
        }
        if chosen.get("head").is_some_and(|h| h == "gap") {
            layers.push(Layer::GlobalAvgPool);
        } else {
            layers.push(Layer::Flatten);
        }
        layers.push(Layer::Dense { out: spec.classes });
    } else {
        let units = cfg.draft.mlp_units[width];
        layers.push(Layer::Flatten);
        for _ in 0..n {
            layers.push(Layer::Dense { out: units });
            layers.push(Layer::Relu);
        }
        layers.push(Layer::Dense { out: spec.classes });
    }
    Net::build(input, layers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chosen(pairs: &[(&str, &str)]) -> Chosen {
        pairs.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    #[test]
    fn a_two_block_cnn() {
        let cfg = Config::builtin();
        let s = crate::parser::parse("recognise digits", &cfg).unwrap();
        let net = draft(&s, &chosen(&[("family", "cnn"), ("depth", "two"), ("width", "narrow"), ("downsample", "maxpool"), ("head", "gap")]), &cfg).unwrap();
        assert_eq!(net.output(), Shape::Vector(10));
        assert_eq!(net.smallest_map, Some(7));
    }

    #[test]
    fn a_strided_cnn_has_no_pools() {
        let cfg = Config::builtin();
        let s = crate::parser::parse("recognise digits", &cfg).unwrap();
        let net = draft(&s, &chosen(&[("family", "cnn"), ("depth", "three"), ("width", "narrow"), ("downsample", "strided"), ("head", "gap")]), &cfg).unwrap();
        assert!(!net.layers.contains(&Layer::MaxPool));
        assert_eq!(net.smallest_map, Some(4));
    }
}
