//! The design written out: what was asked and from which words, every
//! decision with the scores of its variants, the layers with their shapes,
//! parameters and work, the checks, the promise, and the finalists.

use crate::checks::group;
use crate::search::describe;
use crate::Design;
use std::fmt::Write as _;

/// What was asked, and from which words.
pub fn request(s: &crate::model::Spec, title: &str) -> String {
    let mut r = String::new();
    let _ = writeln!(r, "Neuras: \"{}\"", s.sentence);
    let _ = writeln!(r, "task: {}: {} x {} x {} images, {} classes   <- \"{}\"", title, s.height, s.width, s.channels, s.classes, s.dataset_words);
    if !s.goals.is_empty() {
        let _ = writeln!(r, "goals: {}", s.goals.iter().map(|(g, w)| format!("{} <- \"{w}\"", g.name())).collect::<Vec<_>>().join(", "));
    }
    if let Some((n, w)) = &s.max_params {
        let _ = writeln!(r, "budget: at most {} parameters   <- \"{w}\"", group(*n));
    }
    if let Some((n, w)) = &s.max_macs {
        let _ = writeln!(r, "budget: at most {} multiply-adds per image   <- \"{w}\"", group(*n));
    }
    r
}

/// The layers with their shapes, parameters and work.
pub fn layers(net: &crate::model::Net) -> String {
    let mut r = String::new();
    let _ = writeln!(r, "\nlayers:");
    let _ = writeln!(r, "  {:>2}  {:<32} {:<16} {:>10} {:>14}", "#", "layer", "output", "params", "multiply-adds");
    let _ = writeln!(r, "  {:>2}  {:<32} {:<16}", 0, "input", net.input.text());
    let mut sh = net.input;
    for (i, (l, &out)) in net.layers.iter().zip(&net.shapes).enumerate() {
        let p = l.params(sh);
        let m = l.macs(sh, out);
        let _ = writeln!(r, "  {:>2}  {:<32} {:<16} {:>10} {:>14}", i + 1, l.name(), out.text(), if p > 0 { group(p) } else { String::new() }, if m > 0 { group(m) } else { String::new() });
        sh = out;
    }
    let rf = net.receptive.map_or("the whole image".to_string(), |v| format!("{v} x {v}"));
    let _ = writeln!(r, "  total: {} parameters ({:.1} kB as f32), {} multiply-adds per image, receptive field {rf}", group(net.params), net.params as f64 * 4.0 / 1000.0, group(net.macs));
    r
}

pub fn design(d: &Design) -> String {
    let s = &d.spec;
    let o = &d.outcome;
    let net = o.winner.net.as_ref().expect("the winner drafted");
    let mut r = request(s, &d.title);
    let w = &o.weights;
    let _ = writeln!(r, "weights: accuracy {:.2}, size {:.2}, speed {:.2}, simplicity {:.2}", w.accuracy, w.size, w.speed, w.simplicity);
    let _ = writeln!(r, "\ndecisions:");
    for dec in &o.decisions {
        let alts = dec.scores.iter().map(|(v, sc)| format!("{v} {sc:.2}")).collect::<Vec<_>>().join(" | ");
        let pin = dec.pinned_by.as_ref().map_or(String::new(), |p| format!("   [fixed by \"{p}\"]"));
        let _ = writeln!(r, "  {:<11} {:<8} {}{}", dec.rule, dec.chosen, dec.meaning, pin);
        let _ = writeln!(r, "  {:<11} {:<8} scores: {alts}", "", "");
    }
    r.push_str(&layers(net));
    let _ = writeln!(r, "\nchecks:");
    for c in &o.winner.checks {
        let _ = writeln!(r, "  {}  {:<16} {}", if c.ok { "ok  " } else { "FAIL" }, c.name, c.detail);
    }
    let _ = writeln!(r, "\npromise: at least {:.1}% accuracy on the {} test images it never trains on (rules.toml [promise]: a rule of thumb for a {} of {} parameters trained as planned)", d.promise * 100.0, s.dataset, o.winner.chosen["family"], group(net.params));
    let p = &d.plan;
    let _ = writeln!(r, "training plan: {} epochs, {} learning rate{}, {}", p.epochs, if p.cosine { "cosine" } else { "constant" }, if p.cosine { format!(" from {}", p.peak) } else { format!(" {}", p.peak) }, if p.shift > 0 { format!("images shifted up to {} pixels", p.shift) } else { "no augmentation".into() });
    let _ = writeln!(r, "\nfinalists:");
    for (i, f) in o.finalists.iter().enumerate() {
        let status = if f.chosen == o.winner.chosen {
            "<- chosen".to_string()
        } else if f.passes() {
            "passes".to_string()
        } else {
            let why: Vec<String> = match &f.net {
                Err(e) => vec![e.clone()],
                Ok(_) => f.checks.iter().filter(|c| !c.ok).map(|c| c.name.to_string()).collect(),
            };
            format!("fails {}", why.join(", "))
        };
        let params = f.net.as_ref().map_or(String::new(), |n| format!("{} params", group(n.params)));
        let _ = writeln!(r, "  {}. {:<58} {:>7.2}  {:>14}  {status}", i + 1, describe(&f.chosen), f.score, params);
    }
    r
}
