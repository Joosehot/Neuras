//! Construction checks: a design that fails one is not offered. Each check
//! says what it measured and what it wanted.

use crate::config::Config;
use crate::model::{Net, Shape, Spec};

#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

fn check(name: &'static str, ok: bool, detail: String) -> Check {
    Check { name, ok, detail }
}

pub fn run(spec: &Spec, net: &Net, cfg: &Config) -> Vec<Check> {
    let mut out = Vec::new();
    out.push(check(
        "shapes",
        true,
        format!("{} -> {}: every layer takes the shape before it", net.input.text(), net.shapes.iter().map(|s| s.text()).collect::<Vec<_>>().join(" -> ")),
    ));
    let classes = net.output() == Shape::Vector(spec.classes);
    out.push(check("head", classes, format!("{} outputs for {} classes", net.output().size(), spec.classes)));
    if let Some(m) = net.smallest_map {
        let want = cfg.checks.min_map;
        out.push(check("smallest map", m >= want, format!("{m} x {m} at its smallest (want at least {want} x {want})")));
    }
    match net.receptive {
        Some(rf) => {
            let side = spec.height.max(spec.width);
            let want = (side as f64 * cfg.checks.min_receptive_share).ceil() as usize;
            // a flattening head joins every position, so it sees the whole
            // image whatever the blocks see; averaging only sees what they do
            let flat = net.layers.contains(&crate::model::Layer::Flatten);
            out.push(check(
                "receptive field",
                rf >= want || flat,
                if flat {
                    format!("each last-block output sees {rf} x {rf} pixels; the flattened head joins them all")
                } else {
                    format!("each last-block output sees {rf} x {rf} pixels of {side} x {side} (want at least {want} before averaging)")
                },
            ));
        }
        None => out.push(check("receptive field", true, format!("dense layers see all {} x {} pixels at once", spec.height, spec.width))),
    }
    if spec.per_node {
        use crate::model::Layer;
        let halves = net.layers.iter().any(|l| matches!(l, Layer::MaxPool | Layer::Conv { stride: 2, .. }));
        let averages = net.layers.contains(&Layer::GlobalAvgPool);
        out.push(check(
            "per node",
            !halves && !averages,
            if !halves && !averages {
                "the answer is one value per node: every map stays full size and the head keeps every node".into()
            } else {
                format!("the answer is one value per node, but the design {}{}", if halves { "halves the maps" } else { "" }, if averages { if halves { " and averages them away" } else { "averages the maps away" } } else { "" })
            },
        ));
    }
    if let Some((max, words)) = &spec.max_params {
        out.push(check("parameters", net.params <= *max, format!("{} parameters (\"{words}\": at most {})", group(net.params), group(*max))));
    }
    if let Some((max, words)) = &spec.max_macs {
        out.push(check("operations", net.macs <= *max, format!("{} multiply-adds per image (\"{words}\": at most {})", group(net.macs), group(*max))));
    }
    out
}

/// 12345 -> 12,345
pub fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Layer;

    #[test]
    fn a_net_over_budget_fails_its_budget_check() {
        let cfg = Config::builtin();
        let s = crate::parser::parse("recognise digits under 1k parameters", &cfg).unwrap();
        let net = Net::build(Shape::Maps { c: 1, h: 28, w: 28 }, vec![Layer::Flatten, Layer::Dense { out: 10 }]).unwrap();
        let c = run(&s, &net, &cfg);
        assert!(!c.iter().find(|c| c.name == "parameters").unwrap().ok);
        assert!(c.iter().find(|c| c.name == "head").unwrap().ok);
    }

    #[test]
    fn a_small_receptive_field_fails() {
        let cfg = Config::builtin();
        let s = crate::parser::parse("recognise digits", &cfg).unwrap();
        let net = Net::build(
            Shape::Maps { c: 1, h: 28, w: 28 },
            vec![Layer::Conv { out: 8, k: 3, stride: 1 }, Layer::Relu, Layer::GlobalAvgPool, Layer::Dense { out: 10 }],
        )
        .unwrap();
        assert!(!run(&s, &net, &cfg).iter().find(|c| c.name == "receptive field").unwrap().ok);
        assert_eq!(group(1234567), "1,234,567");
    }
}
