//! rules.toml: every number Neuras uses, loaded and checked once.

use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Axes {
    pub accuracy: f64,
    pub size: f64,
    pub speed: f64,
    pub simplicity: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Goals {
    pub boost: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Dataset {
    pub title: String,
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    pub classes: usize,
    pub dir: String,
    pub labels: Vec<String>,
    /// the answer is one value per input node (a board): nothing may be
    /// halved, averaged or shifted
    #[serde(default)]
    pub per_node: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RuleConfig {
    pub weight: f64,
    pub variants: BTreeMap<String, Axes>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Draft {
    pub cnn_channels: BTreeMap<String, usize>,
    pub mlp_units: BTreeMap<String, usize>,
    pub kernel: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Search {
    pub beam: usize,
    pub finalists: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Checks {
    pub min_receptive_share: f64,
    pub min_map: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Train {
    pub short_epochs: usize,
    pub long_epochs: usize,
    pub cosine_peak: f64,
    pub shift: usize,
    pub batch: usize,
    pub learning_rate: f64,
    pub seed: u64,
    pub samples: usize,
    pub chunks: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Space {
    pub depths: Vec<usize>,
    pub cnn_channels: Vec<usize>,
    pub kernels: Vec<usize>,
    pub mlp_units: Vec<usize>,
    pub learning_rates: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Tournament {
    pub rungs: Vec<usize>,
    pub validation: Vec<usize>,
    pub keep: usize,
    pub holdout: usize,
    pub tolerance: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub weights: Axes,
    pub goals: Goals,
    pub datasets: BTreeMap<String, Dataset>,
    pub rules: BTreeMap<String, RuleConfig>,
    pub draft: Draft,
    pub search: Search,
    pub checks: Checks,
    /// dataset -> family -> [(parameters, accuracy)], ascending
    pub promise: BTreeMap<String, BTreeMap<String, Vec<[f64; 2]>>>,
    /// dataset -> variant -> accuracy it adds to the promise
    pub promise_bonus: BTreeMap<String, BTreeMap<String, f64>>,
    pub train: Train,
    pub space: Space,
    pub tournament: Tournament,
}

/// The decisions, in the order the search makes them, with their variants.
pub const DECISIONS: &[(&str, &[&str])] = &[
    ("family", &["cnn", "mlp"]),
    ("depth", &["one", "two", "three"]),
    ("width", &["narrow", "medium", "wide"]),
    ("block", &["single", "double"]),
    ("downsample", &["maxpool", "strided"]),
    ("head", &["gap", "flatten"]),
    ("augment", &["none", "shift"]),
    ("schedule", &["constant", "cosine"]),
    ("training", &["short", "long"]),
];

impl Config {
    /// The accuracy a design of this family and size promises on a task:
    /// between the table's points on a log scale of parameters.
    pub fn promise(&self, dataset: &str, family: &str, params: u64, chosen: &BTreeMap<String, String>) -> f64 {
        let base = self.promise_base(dataset, family, params);
        // what the chosen training (and blocks) add, capped short of perfect
        let bonus: f64 = self.promise_bonus.get(dataset).map_or(0.0, |b| chosen.values().filter_map(|v| b.get(v)).sum());
        (base + bonus).min(0.995)
    }

    /// The promise for the plain recipe: short, constant, no augmentation.
    pub fn promise_base(&self, dataset: &str, family: &str, params: u64) -> f64 {
        let t = &self.promise[dataset][family];
        let x = (params.max(1) as f64).ln();
        if x <= t[0][0].ln() {
            return t[0][1];
        }
        for w in t.windows(2) {
            let (a, b) = (w[0][0].ln(), w[1][0].ln());
            if x <= b {
                return w[0][1] + (w[1][1] - w[0][1]) * (x - a) / (b - a);
            }
        }
        t[t.len() - 1][1]
    }

    pub fn builtin() -> Config {
        Config::parse(include_str!("../rules.toml")).expect("the built-in rules.toml is valid")
    }

    pub fn load(path: &Path) -> anyhow::Result<Config> {
        let text = std::fs::read_to_string(path)?;
        Config::parse(&text).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Config, String> {
        let c: Config = toml::from_str(text).map_err(|e| e.to_string())?;
        // every decision and variant the code knows must have its numbers
        for (rule, variants) in DECISIONS {
            let r = c.rules.get(*rule).ok_or_else(|| format!("missing [rules.{rule}]"))?;
            for v in *variants {
                if !r.variants.contains_key(*v) {
                    return Err(format!("missing variant {v} in [rules.{rule}]"));
                }
            }
        }
        for w in ["narrow", "medium", "wide"] {
            if !c.draft.cnn_channels.contains_key(w) || !c.draft.mlp_units.contains_key(w) {
                return Err(format!("missing width {w} in [draft]"));
            }
        }
        for (name, d) in &c.datasets {
            if !d.labels.is_empty() && d.labels.len() != d.classes {
                return Err(format!("[datasets.{name}]: {} labels for {} classes", d.labels.len(), d.classes));
            }
            let p = c.promise.get(name).ok_or_else(|| format!("missing [promise] for {name}"))?;
            for f in ["cnn", "mlp"] {
                let t = p.get(f).ok_or_else(|| format!("missing promise {name}.{f}"))?;
                if t.is_empty() || t.windows(2).any(|w| w[1][0] <= w[0][0]) {
                    return Err(format!("promise {name}.{f}: points must rise in parameters"));
                }
            }
        }
        let t = &c.tournament;
        if t.rungs.is_empty() || t.rungs.len() != t.validation.len() || t.keep < 2 {
            return Err("[tournament]: rungs and validation must pair up, keep at least 2".into());
        }
        if c.space.depths.is_empty() || c.space.cnn_channels.is_empty() || c.space.kernels.is_empty() || c.space.learning_rates.is_empty() {
            return Err("[space]: every list needs a value".into());
        }
        if c.train.chunks == 0 || c.train.batch == 0 {
            return Err("[train] chunks and batch must be at least 1".into());
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_rules_load() {
        let c = Config::builtin();
        assert_eq!(c.datasets["mnist"].classes, 10);
        assert!(c.rules["family"].variants.contains_key("cnn"));
    }

    #[test]
    fn a_promise_rises_with_size() {
        let c = Config::builtin();
        assert!(c.promise_base("mnist", "cnn", 5000) < c.promise_base("mnist", "cnn", 50000));
        assert_eq!(c.promise_base("mnist", "cnn", 10), 0.80);
        assert!((c.promise_base("mnist", "cnn", 20000) - 0.97).abs() < 1e-9);
        let mut chosen = BTreeMap::new();
        chosen.insert("training".to_string(), "long".to_string());
        assert!(c.promise("mnist", "cnn", 20000, &chosen) > 0.97);
    }

    #[test]
    fn a_missing_variant_is_refused() {
        let text = include_str!("../rules.toml").replace("variants.strided", "variants.other");
        assert!(Config::parse(&text).unwrap_err().contains("strided"));
    }
}
