//! Beam search over the decisions. Each variant is scored on accuracy,
//! size, speed and simplicity, weighted by [weights] and boosted by the
//! sentence's goals; a pin leaves only its variant. The best finalists are
//! drafted and checked; the first to pass every check wins.

use crate::checks::{self, Check};
use crate::config::{Axes, Config};
use crate::draft::draft;
use crate::lexicon::Goal;
use crate::model::{Net, Spec};
use crate::rules::{self, Chosen};

/// One decision as made: the variants it weighed and their scores.
#[derive(Clone, Debug)]
pub struct Decision {
    pub rule: &'static str,
    pub chosen: String,
    pub scores: Vec<(String, f64)>,
    pub pinned_by: Option<String>,
    pub meaning: String,
}

#[derive(Clone, Debug)]
pub struct Finalist {
    pub chosen: Chosen,
    pub score: f64,
    pub net: Result<Net, String>,
    pub checks: Vec<Check>,
}

impl Finalist {
    pub fn passes(&self) -> bool {
        self.net.is_ok() && self.checks.iter().all(|c| c.ok)
    }
}

#[derive(Clone, Debug)]
pub struct Outcome {
    pub winner: Finalist,
    pub decisions: Vec<Decision>,
    pub finalists: Vec<Finalist>,
    pub weights: Axes,
}

/// The weights after the sentence's goals.
pub fn weights(spec: &Spec, cfg: &Config) -> Axes {
    let mut w = cfg.weights;
    for (g, _) in &spec.goals {
        match g {
            Goal::Accuracy => w.accuracy *= cfg.goals.boost,
            Goal::Size => w.size *= cfg.goals.boost,
            Goal::Speed => w.speed *= cfg.goals.boost,
            Goal::Simplicity => w.simplicity *= cfg.goals.boost,
        }
    }
    w
}

fn score(a: &Axes, w: &Axes) -> f64 {
    a.accuracy * w.accuracy + a.size * w.size + a.speed * w.speed + a.simplicity * w.simplicity
}

pub fn search(spec: &Spec, cfg: &Config) -> Result<Outcome, Vec<String>> {
    let w = weights(spec, cfg);
    let all = rules::all();
    let mut beam: Vec<(Chosen, f64)> = vec![(Chosen::new(), 0.0)];
    for rule in &all {
        let rc = &cfg.rules[rule.name()];
        let mut next = Vec::new();
        for (chosen, s) in &beam {
            if !rule.applies(spec, chosen) {
                next.push((chosen.clone(), *s));
                continue;
            }
            for (v, axes) in &rc.variants {
                if let Some((p, _)) = spec.pins.get(rule.name()) {
                    if p != v {
                        continue;
                    }
                }
                let mut c = chosen.clone();
                c.insert(rule.name().to_string(), v.clone());
                next.push((c, s + rc.weight * score(axes, &w)));
            }
        }
        // best first; ties by the choices' names, so the order never varies
        next.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| format!("{:?}", a.0).cmp(&format!("{:?}", b.0))));
        next.truncate(cfg.search.beam);
        beam = next;
    }
    let mut finalists: Vec<Finalist> = beam
        .into_iter()
        .map(|(chosen, score)| {
            let net = draft(spec, &chosen, cfg);
            let checks = net.as_ref().map(|n| checks::run(spec, n, cfg)).unwrap_or_default();
            Finalist { chosen, score, net, checks }
        })
        .collect();
    let Some(wi) = finalists.iter().position(|f| f.passes()) else {
        let mut why = vec!["no design passes every check; the best tried:".to_string()];
        for f in finalists.iter().take(cfg.search.finalists) {
            let failed: Vec<String> = match &f.net {
                Err(e) => vec![e.clone()],
                Ok(_) => f.checks.iter().filter(|c| !c.ok).map(|c| format!("{}: {}", c.name, c.detail)).collect(),
            };
            why.push(format!("  {}: {}", describe(&f.chosen), failed.join("; ")));
        }
        return Err(why);
    };
    let winner = finalists[wi].clone();
    // the decisions as the winner made them, with every variant's score
    let mut decisions = Vec::new();
    for rule in &all {
        let Some(v) = winner.chosen.get(rule.name()) else { continue };
        let rc = &cfg.rules[rule.name()];
        let mut scores: Vec<(String, f64)> = rc.variants.iter().map(|(n, a)| (n.clone(), rc.weight * score(a, &w))).collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        decisions.push(Decision {
            rule: rule.name(),
            chosen: v.clone(),
            scores,
            pinned_by: spec.pins.get(rule.name()).map(|(_, words)| words.clone()),
            meaning: rule.meaning(v, &winner.chosen),
        });
    }
    finalists.truncate(cfg.search.finalists.max(wi + 1));
    Ok(Outcome { winner, decisions, finalists, weights: w })
}

/// "cnn, two, medium, maxpool, gap"
pub fn describe(c: &Chosen) -> String {
    crate::config::DECISIONS.iter().filter_map(|(d, _)| c.get(*d).map(|v| format!("{d}={v}"))).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_sentence_always_wins_the_same_design() {
        let cfg = Config::builtin();
        let s = crate::parser::parse("a network that recognises handwritten digits", &cfg).unwrap();
        let a = search(&s, &cfg).unwrap();
        let b = search(&s, &cfg).unwrap();
        assert_eq!(a.winner.chosen, b.winner.chosen);
        assert!(a.winner.passes());
    }

    #[test]
    fn a_tight_budget_gets_a_smaller_net() {
        let cfg = Config::builtin();
        let free = search(&crate::parser::parse("recognise digits", &cfg).unwrap(), &cfg).unwrap();
        let tight = search(&crate::parser::parse("recognise digits under 10k parameters", &cfg).unwrap(), &cfg).unwrap();
        let p = |o: &Outcome| o.winner.net.as_ref().unwrap().params;
        assert!(p(&tight) <= 10_000);
        assert!(p(&tight) < p(&free));
    }

    #[test]
    fn an_impossible_budget_says_why() {
        let cfg = Config::builtin();
        let e = search(&crate::parser::parse("recognise digits under 100 parameters", &cfg).unwrap(), &cfg).unwrap_err();
        assert!(e[0].contains("no design"));
    }

    #[test]
    fn a_pin_is_kept() {
        let cfg = Config::builtin();
        let o = search(&crate::parser::parse("an mlp for digits", &cfg).unwrap(), &cfg).unwrap();
        assert_eq!(o.winner.chosen["family"], "mlp");
    }
}
