//! The rules of chess as a task: a position in (17 planes of 8 x 8: own and
//! enemy pieces by kind, the castling rights, the en passant square, seen
//! from the side to move), the network out (every legal move as a from-to
//! edge, the nodes each side strikes, check / mate / stalemate). The answers
//! come from Nuome's rules, proved by perft; nothing else is taught. The
//! measure is strict: a position counts only when the whole set of legal
//! moves is exactly right.
//!
//! File (nuome --ideas chess-rules-data): "NUOMERULES1", a u32 count, then
//! per position 665 bytes: 17 x 64 input bits, 64 x 64 move bits (to * 64 +
//! from), 2 x 64 strike bits, one flag byte (1 check, 2 mate, 4 stalemate).

use super::net::{Model, Rng};
use crate::config::Config;
use crate::model::Net;
use std::path::Path;
use std::time::Instant;

pub const PLANES: usize = 17;
pub const IN: usize = PLANES * 64;
pub const MOVES: usize = 64 * 64;
pub const OUT: usize = MOVES + 128 + 3;
const RECORD: usize = (IN + MOVES + 128) / 8 + 1;

pub struct Set {
    pub n: usize,
    /// n x IN
    pub x: Vec<f32>,
    /// n x OUT
    pub y: Vec<f32>,
}

fn bit(r: &[u8], i: usize) -> bool {
    r[i / 8] >> (i % 8) & 1 == 1
}

pub fn load(path: &Path, max: usize) -> Result<Set, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < 15 || &b[..11] != b"NUOMERULES1" {
        return Err(format!("{}: not a NUOMERULES1 file", path.display()));
    }
    let count = u32::from_le_bytes([b[11], b[12], b[13], b[14]]) as usize;
    let n = if max == 0 { count } else { count.min(max) };
    let mut x = Vec::with_capacity(n * IN);
    let mut y = Vec::with_capacity(n * OUT);
    for k in 0..n {
        let r = &b[15 + k * RECORD..15 + (k + 1) * RECORD];
        x.extend((0..IN).map(|i| bit(r, i) as u8 as f32));
        y.extend((0..MOVES + 128).map(|i| bit(r, IN + i) as u8 as f32));
        let f = r[RECORD - 1];
        y.extend([(f & 1) as f32, (f >> 1 & 1) as f32, (f >> 2 & 1) as f32]);
    }
    Ok(Set { n, x, y })
}

pub struct Scores {
    pub positions: usize,
    /// the whole set of legal moves exactly right
    pub moves_exact: usize,
    /// the strike maps of both sides exactly right
    pub strikes_exact: usize,
    /// check, mate and stalemate all right
    pub flags_right: usize,
    /// move bits: right among the true moves, and false moves claimed
    pub move_recall: f64,
    pub move_precision: f64,
}

/// What the model says: a bit is on when its output is above 0.
pub fn score(model: &Model, set: &Set, chunks: usize) -> Scores {
    let per = set.n.div_ceil(chunks).max(1);
    let parts: Vec<(usize, usize, usize, usize, usize, usize)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..chunks)
            .map(|c| {
                s.spawn(move || {
                    let (a, b) = (c * per, ((c + 1) * per).min(set.n));
                    let (mut me, mut se, mut fr, mut tp, mut fp, mut fnn) = (0, 0, 0, 0, 0, 0);
                    for i in a..b {
                        let out = model.outputs(&set.x[i * IN..(i + 1) * IN]);
                        let y = &set.y[i * OUT..(i + 1) * OUT];
                        let mut ok_m = true;
                        for j in 0..MOVES {
                            let p = out[j] > 0.0;
                            let t = y[j] > 0.5;
                            if p != t {
                                ok_m = false;
                            }
                            tp += (p && t) as usize;
                            fp += (p && !t) as usize;
                            fnn += (!p && t) as usize;
                        }
                        me += ok_m as usize;
                        se += (MOVES..MOVES + 128).all(|j| (out[j] > 0.0) == (y[j] > 0.5)) as usize;
                        fr += (MOVES + 128..OUT).all(|j| (out[j] > 0.0) == (y[j] > 0.5)) as usize;
                    }
                    (me, se, fr, tp, fp, fnn)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("score thread")).collect()
    });
    let (me, se, fr, tp, fp, fnn) = parts.iter().fold((0, 0, 0, 0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3, a.4 + b.4, a.5 + b.5));
    Scores {
        positions: set.n,
        moves_exact: me,
        strikes_exact: se,
        flags_right: fr,
        move_recall: tp as f64 / (tp + fnn).max(1) as f64,
        move_precision: tp as f64 / (tp + fp).max(1) as f64,
    }
}

pub struct Trained {
    pub model: Model,
    pub log: Vec<String>,
    pub test: Scores,
}

/// Train `net` on the rules: sigmoid cross-entropy over every output bit
/// (a true move bit weighs `pos_weight`: moves are few among 4096), Adam,
/// batches split over threads in a fixed order, the same seed the same
/// weights. Then the strict scores on the test positions.
pub fn train(net: &Net, dir: &Path, cfg: &Config, epochs: usize, samples: usize, lr: f64, mut progress: impl FnMut(&str)) -> Result<Trained, String> {
    let t = &cfg.train;
    let tr = load(&dir.join("rules_train.bin"), samples)?;
    let te = load(&dir.join("rules_test.bin"), 0)?;
    progress(&format!("  {} training positions, {} test positions", tr.n, te.n));
    let mut model = Model::new(net, t.seed);
    let pos_weight = 4.0f32;
    let mut order: Vec<usize> = (0..tr.n).collect();
    let mut log = Vec::new();
    let steps_total = (epochs * tr.n.div_ceil(t.batch)).max(1);
    let mut step = 0usize;
    for e in 0..epochs {
        let start = Instant::now();
        let mut rng = Rng::new(t.seed ^ (0xC4E55_u64 + e as u64));
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let mut loss = 0.0f64;
        for batch in order.chunks(t.batch) {
            let per = batch.len().div_ceil(t.chunks).max(1);
            let parts: Vec<(Vec<Vec<f32>>, f64)> = std::thread::scope(|s| {
                let model = &model;
                let tr = &tr;
                let hs: Vec<_> = batch
                    .chunks(per)
                    .map(|part| {
                        s.spawn(move || {
                            let mut g = model.zero_grads();
                            let mut l = 0.0f64;
                            for &i in part {
                                let trace = model.forward(&tr.x[i * IN..(i + 1) * IN]);
                                l += model.backward_bce(&trace, &tr.y[i * OUT..(i + 1) * OUT], pos_weight, &mut g) as f64;
                            }
                            (g, l)
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().expect("training thread")).collect()
            });
            let mut g = model.zero_grads();
            for (pg, l) in &parts {
                for (a, b) in g.iter_mut().zip(pg) {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                }
                loss += l;
            }
            let k = 1.0 / batch.len() as f32;
            for a in g.iter_mut() {
                for x in a.iter_mut() {
                    *x *= k;
                }
            }
            let rate = lr * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / steps_total as f64).cos());
            step += 1;
            model.adam(&g, rate);
        }
        let line = format!("  epoch {}: loss {:.2} per position, {:.1} s", e + 1, loss / tr.n as f64, start.elapsed().as_secs_f64());
        progress(&line);
        log.push(line);
    }
    let test = score(&model, &te, t.chunks);
    Ok(Trained { model, log, test })
}

pub fn report(s: &Scores) -> String {
    let pct = |n: usize| format!("{:.2}% ({n}/{})", 100.0 * n as f64 / s.positions.max(1) as f64, s.positions);
    format!(
        "the rules, on {} positions never seen:\n  the whole set of legal moves exactly right: {}\n  the strikes of both sides exactly right:    {}\n  check, mate and stalemate all right:        {}\n  move bits: {:.2}% of the true moves found, {:.2}% of the claimed moves true\n",
        s.positions,
        pct(s.moves_exact),
        pct(s.strikes_exact),
        pct(s.flags_right),
        s.move_recall * 100.0,
        s.move_precision * 100.0
    )
}
