//! The proof: the designed network trained on its task and measured on the
//! test set it never saw. Mini-batches with Adam; each batch is split into a
//! fixed number of chunks, one thread each, and their gradients summed in
//! order, so the same design trains to the same weights on any machine.

pub mod data;
pub mod net;

use crate::config::Config;
use crate::model::Net;
use net::{Model, Rng};
use std::path::Path;
use std::time::Instant;

pub mod rules;

pub struct Epoch {
    pub loss: f64,
    pub train_accuracy: f64,
    pub seconds: f64,
}

pub struct Trained {
    pub epochs: Vec<Epoch>,
    pub samples: usize,
    pub test_accuracy: f64,
    /// (correct, total) per class
    pub per_class: Vec<(usize, usize)>,
    /// the most frequent mistakes: (true class, predicted class, count)
    pub confusions: Vec<(usize, usize, usize)>,
    pub model: Model,
}

/// How the design is trained, from its training decisions.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub epochs: usize,
    /// learning rate (the peak, with a cosine)
    pub peak: f64,
    pub cosine: bool,
    /// the most an image is shifted, in pixels (0 = no augmentation)
    pub shift: usize,
}

impl Plan {
    pub fn from(chosen: &crate::rules::Chosen, cfg: &Config) -> Plan {
        let t = &cfg.train;
        let cosine = chosen.get("schedule").is_some_and(|s| s == "cosine");
        Plan {
            epochs: if chosen.get("training").is_some_and(|s| s == "long") { t.long_epochs } else { t.short_epochs },
            peak: if cosine { t.learning_rate * t.cosine_peak } else { t.learning_rate },
            cosine,
            shift: if chosen.get("augment").is_some_and(|s| s == "shift") { t.shift } else { 0 },
        }
    }
}

pub struct Options {
    pub plan: Plan,
    pub samples: usize,
}

/// The image moved by (dx, dy) pixels, zeros where it moved in from.
fn shifted(x: &[f32], h: usize, w: usize, dx: isize, dy: isize) -> Vec<f32> {
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        let sy = y as isize - dy;
        if sy < 0 || sy >= h as isize {
            continue;
        }
        for xx in 0..w {
            let sx = xx as isize - dx;
            if sx >= 0 && sx < w as isize {
                out[y * w + xx] = x[sy as usize * w + sx as usize];
            }
        }
    }
    out
}

pub fn train(net: &Net, dir: &Path, classes: usize, cfg: &Config, opts: &Options, mut progress: impl FnMut(&str)) -> Result<Trained, String> {
    let d = data::load(dir)?;
    let t = &cfg.train;
    let pixels = d.height * d.width;
    let mut model = Model::new(net, t.seed);
    let mut order: Vec<usize> = (0..d.train.n).collect();
    let samples = if opts.samples == 0 { d.train.n } else { opts.samples.min(d.train.n) };
    let chunks = t.chunks;
    let mut epochs = Vec::new();
    let plan = &opts.plan;
    let steps_total = (opts.plan.epochs * samples.div_ceil(t.batch)).max(1);
    let mut step = 0usize;
    for e in 0..plan.epochs {
        let start = Instant::now();
        // a new order each epoch, from the seed
        let mut rng = Rng::new(t.seed ^ (0xE90C_u64 + e as u64));
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let picked = &order[..samples];
        let (mut loss, mut right) = (0.0f64, 0usize);
        for batch in picked.chunks(t.batch) {
            let per = batch.len().div_ceil(chunks);
            let parts: Vec<(Vec<Vec<f32>>, f64, usize)> = std::thread::scope(|s| {
                let model = &model;
                let train = &d.train;
                let handles: Vec<_> = batch
                    .chunks(per.max(1))
                    .map(|part| {
                        s.spawn(move || {
                            let mut g = model.zero_grads();
                            let (mut l, mut r) = (0.0f64, 0usize);
                            for &i in part {
                                let x = &train.x[i * pixels..(i + 1) * pixels];
                                // a shift of its own for this image this epoch, from the seed
                                let moved;
                                let x = if plan.shift > 0 {
                                    let mut r = Rng::new(t.seed ^ ((e as u64) << 32) ^ (i as u64).wrapping_mul(0x9E37_79B9));
                                    let s = plan.shift * 2 + 1;
                                    let (dx, dy) = (r.below(s) as isize - plan.shift as isize, r.below(s) as isize - plan.shift as isize);
                                    moved = shifted(x, d.height, d.width, dx, dy);
                                    &moved[..]
                                } else {
                                    x
                                };
                                let tr = model.forward(x);
                                let (li, ok) = model.backward(&tr, train.y[i] as usize, &mut g);
                                l += li as f64;
                                r += ok as usize;
                            }
                            (g, l, r)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("training thread")).collect()
            });
            // summed in chunk order: the same sum on any machine
            let mut g = model.zero_grads();
            for (pg, l, r) in &parts {
                for (a, b) in g.iter_mut().zip(pg) {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                }
                loss += l;
                right += r;
            }
            let k = 1.0 / batch.len() as f32;
            for a in g.iter_mut() {
                for x in a.iter_mut() {
                    *x *= k;
                }
            }
            let lr = if plan.cosine { plan.peak * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / steps_total as f64).cos()) } else { plan.peak };
            step += 1;
            model.adam(&g, lr);
        }
        let ep = Epoch { loss: loss / samples as f64, train_accuracy: right as f64 / samples as f64, seconds: start.elapsed().as_secs_f64() };
        progress(&format!("  epoch {}: loss {:.4}, train accuracy {:.2}%, {:.1} s", e + 1, ep.loss, ep.train_accuracy * 100.0, ep.seconds));
        epochs.push(ep);
    }
    // the test set, every image, in parallel
    let n = d.test.n;
    let per = n.div_ceil(chunks);
    let preds: Vec<usize> = std::thread::scope(|s| {
        let model = &model;
        let test = &d.test;
        let handles: Vec<_> = (0..chunks)
            .map(|c| {
                s.spawn(move || {
                    let (a, b) = (c * per, ((c + 1) * per).min(n));
                    (a..b).map(|i| model.predict(&test.x[i * pixels..(i + 1) * pixels])).collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("test thread")).collect()
    });
    let mut per_class = vec![(0usize, 0usize); classes];
    let mut confusion = vec![vec![0usize; classes]; classes];
    for (i, &p) in preds.iter().enumerate() {
        let y = d.test.y[i] as usize;
        per_class[y].1 += 1;
        if p == y {
            per_class[y].0 += 1;
        } else {
            confusion[y][p] += 1;
        }
    }
    let correct: usize = per_class.iter().map(|c| c.0).sum();
    let mut confusions: Vec<(usize, usize, usize)> = (0..classes).flat_map(|a| (0..classes).map(move |b| (a, b))).map(|(a, b)| (a, b, confusion[a][b])).filter(|c| c.2 > 0).collect();
    confusions.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
    confusions.truncate(3);
    Ok(Trained { epochs, samples, test_accuracy: correct as f64 / n as f64, per_class, confusions, model })
}

/// One design trained on one thread: one pass over `idx` in batches of
/// `batch` at a constant learning rate. Deterministic: no threads, a fixed order.
pub fn fit_one(model: &mut Model, x: &[f32], y: &[u8], pixels: usize, idx: &[usize], batch: usize, lr: f64) {
    for b in idx.chunks(batch) {
        let mut g = model.zero_grads();
        for &i in b {
            let t = model.forward(&x[i * pixels..(i + 1) * pixels]);
            model.backward(&t, y[i] as usize, &mut g);
        }
        let k = 1.0 / b.len() as f32;
        for a in g.iter_mut() {
            for v in a.iter_mut() {
                *v *= k;
            }
        }
        model.adam(&g, lr);
    }
}

/// The share of `idx` the model classifies right.
pub fn accuracy_on(model: &Model, x: &[f32], y: &[u8], pixels: usize, idx: &[usize]) -> f64 {
    let right = idx.iter().filter(|&&i| model.predict(&x[i * pixels..(i + 1) * pixels]) == y[i] as usize).count();
    right as f64 / idx.len().max(1) as f64
}
