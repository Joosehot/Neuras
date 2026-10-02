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

pub struct Options {
    pub epochs: usize,
    pub samples: usize,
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
    for e in 0..opts.epochs {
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
            model.adam(&g, t.learning_rate);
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
