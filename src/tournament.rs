//! The search by training. The rules say what a design may be ([space] in
//! rules.toml), the checks and the sentence say which designs are allowed;
//! then every allowed design is trained and measured, and the best wins.
//!
//! Thousands of full trainings would take days, so the designs run a
//! tournament (successive halving): each rung trains every design still in,
//! from scratch, for one pass over a few training images, and measures it
//! on held-out images; the best third goes on to a rung with four times the
//! images. The judges are the last training images, held out: the test set
//! is never seen until the winner is trained in full and measured once.
//!
//! Each design trains on one thread, many at once; a design's result does
//! not depend on which thread ran it or when.

use crate::checks::{self, group};
use crate::config::Config;
use crate::lexicon::Goal;
use crate::model::{Layer, Net, Shape, Spec};
use crate::train::net::{Model, Rng};
use crate::train::{accuracy_on, data, fit_one};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// One design and how it learns.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub cnn: bool,
    /// blocks (cnn) or hidden layers (mlp)
    pub depth: usize,
    /// first block's channels (cnn) or hidden units (mlp)
    pub width: usize,
    pub kernel: usize,
    pub double: bool,
    pub strided: bool,
    pub gap: bool,
    pub lr: f64,
}

impl Candidate {
    pub fn layers(&self, classes: usize) -> Vec<Layer> {
        let mut l = Vec::new();
        if self.cnn {
            for b in 0..self.depth {
                let out = self.width << b;
                if self.double {
                    l.push(Layer::Conv { out, k: self.kernel, stride: 1 });
                    l.push(Layer::Relu);
                }
                l.push(Layer::Conv { out, k: self.kernel, stride: if self.strided { 2 } else { 1 } });
                l.push(Layer::Relu);
                if !self.strided {
                    l.push(Layer::MaxPool);
                }
            }
            l.push(if self.gap { Layer::GlobalAvgPool } else { Layer::Flatten });
        } else {
            l.push(Layer::Flatten);
            for _ in 0..self.depth {
                l.push(Layer::Dense { out: self.width });
                l.push(Layer::Relu);
            }
        }
        l.push(Layer::Dense { out: classes });
        l
    }

    pub fn describe(&self) -> String {
        if self.cnn {
            format!(
                "cnn {}x{} {} k{} {} {} lr {}",
                self.depth,
                if self.double { "double" } else { "single" },
                (0..self.depth).map(|b| (self.width << b).to_string()).collect::<Vec<_>>().join("-"),
                self.kernel,
                if self.strided { "strided" } else { "maxpool" },
                if self.gap { "avg-head" } else { "flat-head" },
                self.lr
            )
        } else {
            format!("mlp {}x{} lr {}", self.depth, self.width, self.lr)
        }
    }
}

/// Every design in the space the sentence allows, with its network.
pub fn candidates(spec: &Spec, cfg: &Config) -> (Vec<(Candidate, Net)>, usize) {
    let sp = &cfg.space;
    let pin = |d: &str| spec.pins.get(d).map(|(v, _)| v.as_str());
    let mut all = Vec::new();
    for &cnn in &[true, false] {
        if pin("family").is_some_and(|f| (f == "cnn") != cnn) {
            continue;
        }
        let widths = if cnn { &sp.cnn_channels } else { &sp.mlp_units };
        for &depth in &sp.depths {
            match pin("depth") {
                Some("one") if depth != 1 => continue,
                Some("three") if depth != 3 => continue,
                _ => {}
            }
            for (wi, &width) in widths.iter().enumerate() {
                // narrow and wide: the lower or upper half of the widths
                match pin("width") {
                    Some("narrow") if wi >= widths.len().div_ceil(2) => continue,
                    Some("wide") if wi < widths.len() / 2 => continue,
                    _ => {}
                }
                let shapes: Vec<(usize, bool, bool, bool)> = if cnn {
                    let mut v = Vec::new();
                    for &k in &sp.kernels {
                        for double in [false, true] {
                            for strided in [false, true] {
                                if pin("downsample").is_some_and(|d| (d == "strided") != strided) {
                                    continue;
                                }
                                for gap in [true, false] {
                                    if pin("head").is_some_and(|h| (h == "gap") != gap) {
                                        continue;
                                    }
                                    v.push((k, double, strided, gap));
                                }
                            }
                        }
                    }
                    v
                } else {
                    vec![(0, false, false, false)]
                };
                for (kernel, double, strided, gap) in shapes {
                    for &lr in &sp.learning_rates {
                        all.push(Candidate { cnn, depth, width, kernel, double, strided, gap, lr });
                    }
                }
            }
        }
    }
    let total = all.len();
    let input = Shape::Maps { c: spec.channels, h: spec.height, w: spec.width };
    let kept = all
        .into_iter()
        .filter_map(|c| {
            let net = Net::build(input, c.layers(spec.classes)).ok()?;
            checks::run(spec, &net, cfg).iter().all(|k| k.ok).then_some((c, net))
        })
        .collect();
    (kept, total)
}

/// One design's record through the tournament.
#[derive(Clone, Debug)]
pub struct Entry {
    pub candidate: Candidate,
    pub net: Net,
    /// validation accuracy at each rung it ran
    pub scores: Vec<f64>,
}

pub struct Result {
    pub space: usize,
    pub allowed: usize,
    pub rungs: Vec<(usize, usize, usize, f64)>,
    /// every design still in at the last rung, best first
    pub board: Vec<Entry>,
    pub winner: Entry,
    pub why: String,
    pub seconds: f64,
}

pub fn run(spec: &Spec, cfg: &Config, mut progress: impl FnMut(&str)) -> std::result::Result<Result, String> {
    let start = Instant::now();
    let ds = &cfg.datasets[&spec.dataset];
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(&ds.dir);
    let d = data::load(&dir)?;
    let pixels = d.height * d.width;
    let t = &cfg.tournament;
    let n = d.train.n;
    if t.holdout >= n {
        return Err("[tournament] holdout is all of the training images".into());
    }
    // the judges: the last `holdout` training images; the rest, shuffled once
    let judges: Vec<usize> = (n - t.holdout..n).collect();
    let mut pool: Vec<usize> = (0..n - t.holdout).collect();
    let mut rng = Rng::new(cfg.train.seed ^ 0x7015);
    for i in (1..pool.len()).rev() {
        pool.swap(i, rng.below(i + 1));
    }
    let (cands, space) = candidates(spec, cfg);
    if cands.is_empty() {
        return Err("no design in [space] passes the checks and the sentence's budgets".into());
    }
    let allowed = cands.len();
    progress(&format!("search: {} designs in the space, {} pass the checks and the sentence; tournament of {} rungs, the best 1/{} going on", group(space as u64), group(allowed as u64), t.rungs.len(), t.keep));
    let mut entries: Vec<Entry> = cands.into_iter().map(|(candidate, net)| Entry { candidate, net, scores: Vec::new() }).collect();
    let threads = std::thread::available_parallelism().map_or(4, |x| x.get());
    let mut rungs = Vec::new();
    for (r, (&images, &val)) in t.rungs.iter().zip(&t.validation).enumerate() {
        let rs = Instant::now();
        let train_idx = &pool[..images.min(pool.len())];
        let val_idx = &judges[..val.min(judges.len())];
        let next = AtomicUsize::new(0);
        let results: Mutex<Vec<(usize, f64)>> = Mutex::new(Vec::new());
        // the heaviest first, so no thread is left with a big one at the end
        let mut order: Vec<usize> = (0..entries.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(entries[i].net.macs));
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= order.len() {
                        break;
                    }
                    let i = order[k];
                    let e = &entries[i];
                    let mut model = Model::new(&e.net, cfg.train.seed);
                    fit_one(&mut model, &d.train.x, &d.train.y, pixels, train_idx, cfg.train.batch, e.candidate.lr);
                    let acc = accuracy_on(&model, &d.train.x, &d.train.y, pixels, val_idx);
                    results.lock().expect("results").push((i, acc));
                });
            }
        });
        for (i, acc) in results.into_inner().expect("results") {
            entries[i].scores.push(acc);
        }
        // best first; ties to the smaller, then by name: always the same order
        entries.sort_by(|a, b| {
            b.scores.last().unwrap_or(&0.0).total_cmp(a.scores.last().unwrap_or(&0.0)).then(a.net.params.cmp(&b.net.params)).then(a.candidate.describe().cmp(&b.candidate.describe()))
        });
        let best = entries[0].scores.last().copied().unwrap_or(0.0);
        let ran = entries.len();
        rungs.push((ran, images, val, rs.elapsed().as_secs_f64()));
        progress(&format!(
            "  rung {}: {} designs x {} images, judged on {}: best {:.2}% ({}), {:.1} s",
            r + 1,
            group(ran as u64),
            group(images as u64),
            group(val as u64),
            best * 100.0,
            entries[0].candidate.describe(),
            rs.elapsed().as_secs_f64()
        ));
        if r + 1 < t.rungs.len() {
            entries.truncate(ran.div_ceil(t.keep).max(1));
        }
    }
    // accuracy first; asked to be small or fast, the lightest close to the best
    let best = entries[0].scores.last().copied().unwrap_or(0.0);
    let goal = spec.goals.iter().find(|(g, _)| matches!(g, Goal::Size | Goal::Speed)).map(|(g, w)| (*g, w.clone()));
    let (wi, why) = match goal {
        Some((g, words)) => {
            let close: Vec<usize> = (0..entries.len()).filter(|&i| entries[i].scores.last().copied().unwrap_or(0.0) >= best - t.tolerance).collect();
            let pick = *close
                .iter()
                .min_by_key(|&&i| if g == Goal::Size { entries[i].net.params } else { entries[i].net.macs })
                .expect("the best is close to itself");
            (pick, format!("the {} of the {} designs within {:.1} points of the best (\"{words}\")", if g == Goal::Size { "smallest" } else { "least work" }, close.len(), t.tolerance * 100.0))
        }
        None => (0, "the most accurate on the held-out images".to_string()),
    };
    let winner = entries[wi].clone();
    Ok(Result { space, allowed, rungs, board: entries, winner, why, seconds: start.elapsed().as_secs_f64() })
}

/// The tournament written out: the rungs and the last rung's leaders.
pub fn report(r: &Result) -> String {
    let mut s = String::new();
    s.push_str(&format!("\nsearch by training: {} designs in [space], {} allowed by the checks and the sentence\n", group(r.space as u64), group(r.allowed as u64)));
    for (i, (ran, images, val, secs)) in r.rungs.iter().enumerate() {
        s.push_str(&format!("  rung {}: {:>5} designs, each trained on {:>6} images, judged on {:>6} held-out: {:.1} s\n", i + 1, group(*ran as u64), group(*images as u64), group(*val as u64), secs));
    }
    s.push_str(&format!("  {:.1} s in all\n\nleaders at the last rung (held-out accuracy at each rung):\n", r.seconds));
    for (i, e) in r.board.iter().take(10).enumerate() {
        let scores = e.scores.iter().map(|v| format!("{:.2}", v * 100.0)).collect::<Vec<_>>().join(" -> ");
        let mark = if e.candidate == r.winner.candidate { "  <- chosen" } else { "" };
        s.push_str(&format!("  {:>2}. {:<52} {:>9} params {:>12} MACs  {scores}{mark}\n", i + 1, e.candidate.describe(), group(e.net.params), group(e.net.macs)));
    }
    s.push_str(&format!("winner: {}: {}\n", r.winner.candidate.describe(), r.why));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_space_is_large_and_the_checks_prune_it() {
        let cfg = Config::builtin();
        let s = crate::parser::parse("recognise digits", &cfg).unwrap();
        let (kept, total) = candidates(&s, &cfg);
        assert!(total >= 1000, "{total}");
        assert!(kept.len() < total);
        assert!(kept.iter().all(|(_, n)| n.output() == Shape::Vector(10)));
    }

    #[test]
    fn a_budget_and_a_pin_narrow_the_field() {
        let cfg = Config::builtin();
        let s = crate::parser::parse("an mlp for digits under 100k parameters", &cfg).unwrap();
        let (kept, _) = candidates(&s, &cfg);
        assert!(!kept.is_empty());
        assert!(kept.iter().all(|(c, n)| !c.cnn && n.params <= 100_000));
    }
}
