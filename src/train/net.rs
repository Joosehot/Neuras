//! The designed network as something that learns: each layer's forward
//! pass, its backward pass (the gradient of the loss), He-initialised
//! weights from a fixed seed, and Adam. Plain loops over f32, one image at
//! a time; the trainer runs images in parallel.

use crate::model::{Layer, Net, Shape};

/// A small, fixed random generator (splitmix64): the same seed, the same weights.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in [0, 1)
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Conv { ic: usize, oc: usize, k: usize, stride: usize, h: usize, w: usize, ho: usize, wo: usize, p: usize },
    Pool { c: usize, h: usize, w: usize },
    Relu,
    Gap { c: usize, hw: usize },
    Flatten,
    Dense { i: usize, o: usize, p: usize },
}

/// The weights: each parametrised layer has a weight and a bias tensor.
pub struct Model {
    ops: Vec<Op>,
    pub params: Vec<Vec<f32>>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    step: u64,
}

/// What one image left behind for its backward pass.
pub struct Trace {
    acts: Vec<Vec<f32>>,
    /// argmax per pooled output, per pool op
    picks: Vec<Vec<u32>>,
}

impl Model {
    pub fn new(net: &Net, seed: u64) -> Model {
        let mut rng = Rng::new(seed);
        let mut ops = Vec::new();
        let mut params: Vec<Vec<f32>> = Vec::new();
        let mut s = net.input;
        for (l, &o) in net.layers.iter().zip(&net.shapes) {
            let op = match (*l, s, o) {
                (Layer::Conv { out, k, stride }, Shape::Maps { c, h, w }, Shape::Maps { h: ho, w: wo, .. }) => {
                    let p = params.len();
                    let fan_in = (c * k * k) as f64;
                    params.push(he(&mut rng, out * c * k * k, fan_in));
                    params.push(vec![0.0; out]);
                    Op::Conv { ic: c, oc: out, k, stride, h, w, ho, wo, p }
                }
                (Layer::MaxPool, Shape::Maps { c, h, w }, _) => Op::Pool { c, h, w },
                (Layer::Relu, _, _) => Op::Relu,
                (Layer::GlobalAvgPool, Shape::Maps { c, h, w }, _) => Op::Gap { c, hw: h * w },
                (Layer::Flatten, _, _) => Op::Flatten,
                (Layer::Dense { out }, Shape::Vector(i), _) => {
                    let p = params.len();
                    params.push(he(&mut rng, out * i, i as f64));
                    params.push(vec![0.0; out]);
                    Op::Dense { i, o: out, p }
                }
                (l, s, _) => panic!("{} on {}: the design was checked before training", l.name(), s.text()),
            };
            ops.push(op);
            s = o;
        }
        let zeros: Vec<Vec<f32>> = params.iter().map(|p| vec![0.0; p.len()]).collect();
        Model { ops, params, m: zeros.clone(), v: zeros, step: 0 }
    }

    pub fn zero_grads(&self) -> Vec<Vec<f32>> {
        self.params.iter().map(|p| vec![0.0; p.len()]).collect()
    }

    /// The class scores for one image, and what the backward pass needs.
    pub fn forward(&self, x: &[f32]) -> Trace {
        let mut acts = vec![x.to_vec()];
        let mut picks = Vec::new();
        for op in &self.ops {
            let a = acts.last().expect("input");
            let y = match *op {
                Op::Conv { ic, oc, k, stride, h, w, ho, wo, p } if ho * wo >= 16 => conv_forward_col(a, &self.params[p], &self.params[p + 1], ic, oc, k, stride, h, w, ho, wo),
                Op::Conv { ic, oc, k, stride, h, w, ho, wo, p } => {
                    let (wt, b) = (&self.params[p], &self.params[p + 1]);
                    let pad = (k / 2) as isize;
                    let mut y = vec![0f32; oc * ho * wo];
                    for o in 0..oc {
                        for oy in 0..ho {
                            for ox in 0..wo {
                                let mut s = b[o];
                                for c in 0..ic {
                                    for ky in 0..k {
                                        let iy = (oy * stride + ky) as isize - pad;
                                        if iy < 0 || iy >= h as isize {
                                            continue;
                                        }
                                        let row = (c * h + iy as usize) * w;
                                        let wrow = ((o * ic + c) * k + ky) * k;
                                        for kx in 0..k {
                                            let ix = (ox * stride + kx) as isize - pad;
                                            if ix >= 0 && ix < w as isize {
                                                s += a[row + ix as usize] * wt[wrow + kx];
                                            }
                                        }
                                    }
                                }
                                y[(o * ho + oy) * wo + ox] = s;
                            }
                        }
                    }
                    y
                }
                Op::Pool { c, h, w } => {
                    let (ho, wo) = (h / 2, w / 2);
                    let mut y = vec![0f32; c * ho * wo];
                    let mut pick = vec![0u32; c * ho * wo];
                    for ch in 0..c {
                        for oy in 0..ho {
                            for ox in 0..wo {
                                let mut best = (f32::NEG_INFINITY, 0usize);
                                for dy in 0..2 {
                                    for dx in 0..2 {
                                        let at = (ch * h + oy * 2 + dy) * w + ox * 2 + dx;
                                        if a[at] > best.0 {
                                            best = (a[at], at);
                                        }
                                    }
                                }
                                let o = (ch * ho + oy) * wo + ox;
                                y[o] = best.0;
                                pick[o] = best.1 as u32;
                            }
                        }
                    }
                    picks.push(pick);
                    y
                }
                Op::Relu => a.iter().map(|v| v.max(0.0)).collect(),
                Op::Gap { c, hw } => (0..c).map(|ch| a[ch * hw..(ch + 1) * hw].iter().sum::<f32>() / hw as f32).collect(),
                Op::Flatten => a.clone(),
                Op::Dense { i, o, p } => {
                    let (wt, b) = (&self.params[p], &self.params[p + 1]);
                    (0..o).map(|r| b[r] + wt[r * i..(r + 1) * i].iter().zip(a).map(|(w, x)| w * x).sum::<f32>()).collect()
                }
            };
            acts.push(y);
        }
        Trace { acts, picks }
    }

    /// Softmax cross-entropy against `label`: the loss, whether the top
    /// score was right, and the gradients added into `grads`.
    pub fn backward(&self, t: &Trace, label: usize, grads: &mut [Vec<f32>]) -> (f32, bool) {
        let logits = t.acts.last().expect("output");
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let loss = -(exps[label] / sum).max(1e-12).ln();
        let top = logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
        let mut d: Vec<f32> = exps.iter().map(|e| e / sum).collect();
        d[label] -= 1.0;
        self.backprop(t, d, grads);
        (loss, top == label)
    }

    /// Squared error against `target` (regression): the loss, and the
    /// gradients added into `grads`.
    pub fn backward_mse(&self, t: &Trace, target: &[f32], grads: &mut [Vec<f32>]) -> f32 {
        let out = t.acts.last().expect("output");
        let d: Vec<f32> = out.iter().zip(target).map(|(o, y)| 2.0 * (o - y)).collect();
        let loss = out.iter().zip(target).map(|(o, y)| (o - y) * (o - y)).sum();
        self.backprop(t, d, grads);
        loss
    }

    /// Sigmoid cross-entropy against 0/1 `target`s (many yes/no answers at
    /// once), a true answer weighing `pos_weight`: the loss, and the
    /// gradients added into `grads`.
    pub fn backward_bce(&self, t: &Trace, target: &[f32], pos_weight: f32, grads: &mut [Vec<f32>]) -> f32 {
        let out = t.acts.last().expect("output");
        let mut loss = 0f32;
        let d: Vec<f32> = out
            .iter()
            .zip(target)
            .map(|(&z, &y)| {
                let p = 1.0 / (1.0 + (-z).exp());
                let w = if y > 0.5 { pos_weight } else { 1.0 };
                loss -= w * (y * p.max(1e-7).ln() + (1.0 - y) * (1.0 - p).max(1e-7).ln());
                w * (p - y)
            })
            .collect();
        self.backprop(t, d, grads);
        loss
    }

    /// The network's raw outputs for one input.
    pub fn outputs(&self, x: &[f32]) -> Vec<f32> {
        self.forward(x).acts.pop().expect("output")
    }

    /// The gradient `d` of the loss at the output, back through every layer.
    fn backprop(&self, t: &Trace, mut d: Vec<f32>, grads: &mut [Vec<f32>]) {
        let mut pick_i = t.picks.len();
        for (li, op) in self.ops.iter().enumerate().rev() {
            let a = &t.acts[li];
            let out = &t.acts[li + 1];
            d = match *op {
                Op::Conv { ic, oc, k, stride, h, w, ho, wo, p } if ho * wo >= 16 => {
                    let (gw, rest) = grads[p..].split_at_mut(1);
                    conv_backward_col(a, &d, &self.params[p], &mut gw[0], &mut rest[0], ic, oc, k, stride, h, w, ho, wo)
                }
                Op::Conv { ic, oc, k, stride, h, w, ho, wo, p } => {
                    let wt = &self.params[p];
                    let pad = (k / 2) as isize;
                    let mut dx = vec![0f32; ic * h * w];
                    let (gw, rest) = grads[p..].split_at_mut(1);
                    let (gw, gb) = (&mut gw[0], &mut rest[0]);
                    for o in 0..oc {
                        for oy in 0..ho {
                            for ox in 0..wo {
                                let g = d[(o * ho + oy) * wo + ox];
                                if g == 0.0 {
                                    continue;
                                }
                                gb[o] += g;
                                for c in 0..ic {
                                    for ky in 0..k {
                                        let iy = (oy * stride + ky) as isize - pad;
                                        if iy < 0 || iy >= h as isize {
                                            continue;
                                        }
                                        let row = (c * h + iy as usize) * w;
                                        let wrow = ((o * ic + c) * k + ky) * k;
                                        for kx in 0..k {
                                            let ix = (ox * stride + kx) as isize - pad;
                                            if ix >= 0 && ix < w as isize {
                                                gw[wrow + kx] += g * a[row + ix as usize];
                                                dx[row + ix as usize] += g * wt[wrow + kx];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    dx
                }
                Op::Pool { .. } => {
                    pick_i -= 1;
                    let mut dx = vec![0f32; a.len()];
                    for (o, &at) in t.picks[pick_i].iter().enumerate() {
                        dx[at as usize] += d[o];
                    }
                    dx
                }
                Op::Relu => d.iter().zip(out).map(|(g, y)| if *y > 0.0 { *g } else { 0.0 }).collect(),
                Op::Gap { c, hw } => {
                    let mut dx = vec![0f32; c * hw];
                    for ch in 0..c {
                        let g = d[ch] / hw as f32;
                        for v in &mut dx[ch * hw..(ch + 1) * hw] {
                            *v = g;
                        }
                    }
                    dx
                }
                Op::Flatten => d,
                Op::Dense { i, o, p } => {
                    let wt = &self.params[p];
                    let mut dx = vec![0f32; i];
                    let (gw, rest) = grads[p..].split_at_mut(1);
                    let (gw, gb) = (&mut gw[0], &mut rest[0]);
                    for r in 0..o {
                        let g = d[r];
                        gb[r] += g;
                        if g == 0.0 {
                            continue;
                        }
                        let row = &wt[r * i..(r + 1) * i];
                        let grow = &mut gw[r * i..(r + 1) * i];
                        for j in 0..i {
                            grow[j] += g * a[j];
                            dx[j] += g * row[j];
                        }
                    }
                    dx
                }
            };
        }
    }

    /// The class the network picks for one image.
    pub fn predict(&self, x: &[f32]) -> usize {
        let t = self.forward(x);
        let l = t.acts.last().expect("output");
        l.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
    }

    /// One Adam step with the batch's mean gradients.
    pub fn adam(&mut self, grads: &[Vec<f32>], lr: f64) {
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        self.step += 1;
        let c1 = 1.0 - b1.powi(self.step as i32);
        let c2 = 1.0 - b2.powi(self.step as i32);
        for ((p, g), (m, v)) in self.params.iter_mut().zip(grads).zip(self.m.iter_mut().zip(self.v.iter_mut())) {
            for j in 0..p.len() {
                let gj = g[j] as f64;
                let mj = b1 * m[j] as f64 + (1.0 - b1) * gj;
                let vj = b2 * v[j] as f64 + (1.0 - b2) * gj * gj;
                m[j] = mj as f32;
                v[j] = vj as f32;
                p[j] -= (lr * (mj / c1) / ((vj / c2).sqrt() + eps)) as f32;
            }
        }
    }
}

/// The input unrolled for a convolution (im2col): one row per weight of a
/// filter (channel, ky, kx), one column per output position, zero where the
/// filter hangs over the edge. A convolution is then a matrix product whose
/// inner loops run along whole maps.
#[allow(clippy::too_many_arguments)]
fn im2col(x: &[f32], ic: usize, k: usize, stride: usize, h: usize, w: usize, ho: usize, wo: usize) -> Vec<f32> {
    let pad = (k / 2) as isize;
    let n = ho * wo;
    let mut col = vec![0f32; ic * k * k * n];
    for c in 0..ic {
        for ky in 0..k {
            for kx in 0..k {
                let row = &mut col[((c * k + ky) * k + kx) * n..][..n];
                for oy in 0..ho {
                    let iy = (oy * stride + ky) as isize - pad;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    let src = &x[(c * h + iy as usize) * w..][..w];
                    for ox in 0..wo {
                        let ix = (ox * stride + kx) as isize - pad;
                        if ix >= 0 && ix < w as isize {
                            row[oy * wo + ox] = src[ix as usize];
                        }
                    }
                }
            }
        }
    }
    col
}

#[allow(clippy::too_many_arguments)]
fn conv_forward_col(x: &[f32], wt: &[f32], b: &[f32], ic: usize, oc: usize, k: usize, stride: usize, h: usize, w: usize, ho: usize, wo: usize) -> Vec<f32> {
    let n = ho * wo;
    let kk = ic * k * k;
    let col = im2col(x, ic, k, stride, h, w, ho, wo);
    let mut y = vec![0f32; oc * n];
    for o in 0..oc {
        let yo = &mut y[o * n..(o + 1) * n];
        yo.fill(b[o]);
        let wo_ = &wt[o * kk..(o + 1) * kk];
        for (j, &wv) in wo_.iter().enumerate() {
            let cr = &col[j * n..(j + 1) * n];
            for (yv, cv) in yo.iter_mut().zip(cr) {
                *yv += wv * cv;
            }
        }
    }
    y
}

/// The backward pass of `conv_forward_col`: weight gradients as dot
/// products of the output gradient with the unrolled input, and the input
/// gradient folded back from the unrolled one (col2im).
#[allow(clippy::too_many_arguments)]
fn conv_backward_col(x: &[f32], d: &[f32], wt: &[f32], gw: &mut [f32], gb: &mut [f32], ic: usize, oc: usize, k: usize, stride: usize, h: usize, w: usize, ho: usize, wo: usize) -> Vec<f32> {
    let n = ho * wo;
    let kk = ic * k * k;
    let col = im2col(x, ic, k, stride, h, w, ho, wo);
    let mut dcol = vec![0f32; kk * n];
    for o in 0..oc {
        let g = &d[o * n..(o + 1) * n];
        gb[o] += g.iter().sum::<f32>();
        for j in 0..kk {
            let cr = &col[j * n..(j + 1) * n];
            gw[o * kk + j] += g.iter().zip(cr).map(|(a, b)| a * b).sum::<f32>();
            let wv = wt[o * kk + j];
            for (dv, gv) in dcol[j * n..(j + 1) * n].iter_mut().zip(g) {
                *dv += wv * gv;
            }
        }
    }
    // col2im
    let pad = (k / 2) as isize;
    let mut dx = vec![0f32; ic * h * w];
    for c in 0..ic {
        for ky in 0..k {
            for kx in 0..k {
                let row = &dcol[((c * k + ky) * k + kx) * n..][..n];
                for oy in 0..ho {
                    let iy = (oy * stride + ky) as isize - pad;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    let base = (c * h + iy as usize) * w;
                    for ox in 0..wo {
                        let ix = (ox * stride + kx) as isize - pad;
                        if ix >= 0 && ix < w as isize {
                            dx[base + ix as usize] += row[oy * wo + ox];
                        }
                    }
                }
            }
        }
    }
    dx
}

fn he(rng: &mut Rng, n: usize, fan_in: f64) -> Vec<f32> {
    let a = (6.0 / fan_in).sqrt();
    (0..n).map(|_| ((rng.unit() * 2.0 - 1.0) * a) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The backward pass agrees with a finite difference of the loss.
    #[test]
    fn gradients_match_finite_differences() {
        let net = Net::build(
            Shape::Maps { c: 1, h: 6, w: 6 },
            vec![
                Layer::Conv { out: 2, k: 3, stride: 1 },
                Layer::Relu,
                Layer::MaxPool,
                Layer::Conv { out: 3, k: 3, stride: 2 },
                Layer::Relu,
                Layer::GlobalAvgPool,
                Layer::Dense { out: 4 },
            ],
        )
        .unwrap();
        let mut model = Model::new(&net, 3);
        let mut rng = Rng::new(9);
        let x: Vec<f32> = (0..36).map(|_| rng.unit() as f32).collect();
        let label = 2;
        let mut g = model.zero_grads();
        let t = model.forward(&x);
        model.backward(&t, label, &mut g);
        let loss = |m: &Model| {
            let t = m.forward(&x);
            let mut g = m.zero_grads();
            m.backward(&t, label, &mut g).0 as f64
        };
        for p in 0..model.params.len() {
            for j in [0, model.params[p].len() / 2, model.params[p].len() - 1] {
                let old = model.params[p][j];
                let h = 1e-3f32;
                model.params[p][j] = old + h;
                let up = loss(&model);
                model.params[p][j] = old - h;
                let down = loss(&model);
                model.params[p][j] = old;
                let numeric = (up - down) / (2.0 * h as f64);
                let analytic = g[p][j] as f64;
                assert!((numeric - analytic).abs() < 2e-2 * (1.0 + analytic.abs()), "param {p}[{j}]: numeric {numeric}, analytic {analytic}");
            }
        }
    }
}
