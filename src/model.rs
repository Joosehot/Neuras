//! What the sentence asked for, and the network that answers it.

use crate::lexicon::Goal;
use std::collections::BTreeMap;

/// The request, with the words behind every part of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub sentence: String,
    /// key in [datasets]
    pub dataset: String,
    pub dataset_words: String,
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    pub classes: usize,
    /// the answer is per input node: no halving, averaging or shifting
    pub per_node: bool,
    /// at most this many parameters / multiply-adds per input
    pub max_params: Option<(u64, String)>,
    pub max_macs: Option<(u64, String)>,
    pub goals: Vec<(Goal, String)>,
    /// decision -> (variant, words)
    pub pins: BTreeMap<String, (String, String)>,
}

/// One layer of a network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    /// k x k convolution, same padding
    Conv { out: usize, k: usize, stride: usize },
    /// 2 x 2 max pooling, stride 2
    MaxPool,
    Relu,
    /// the mean of each feature map
    GlobalAvgPool,
    Flatten,
    Dense { out: usize },
}

/// The shape a layer outputs: feature maps (c, h, w) or a vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Maps { c: usize, h: usize, w: usize },
    Vector(usize),
}

impl Shape {
    pub fn size(self) -> usize {
        match self {
            Shape::Maps { c, h, w } => c * h * w,
            Shape::Vector(n) => n,
        }
    }
    pub fn text(self) -> String {
        match self {
            Shape::Maps { c, h, w } => format!("{c} x {h} x {w}"),
            Shape::Vector(n) => format!("{n}"),
        }
    }
}

impl Layer {
    pub fn name(self) -> String {
        match self {
            Layer::Conv { out, k, stride } if stride == 1 => format!("conv {k}x{k}, {out} channels"),
            Layer::Conv { out, k, stride } => format!("conv {k}x{k} stride {stride}, {out} channels"),
            Layer::MaxPool => "max pool 2x2".into(),
            Layer::Relu => "relu".into(),
            Layer::GlobalAvgPool => "global average pool".into(),
            Layer::Flatten => "flatten".into(),
            Layer::Dense { out } => format!("dense, {out} units"),
        }
    }

    /// The output shape, or why the layer cannot take its input.
    pub fn output(self, input: Shape) -> Result<Shape, String> {
        match (self, input) {
            (Layer::Conv { out, k, stride }, Shape::Maps { h, w, .. }) => {
                let pad = k / 2;
                let o = |n: usize| (n + 2 * pad).checked_sub(k).map(|v| v / stride + 1);
                match (o(h), o(w)) {
                    (Some(ho), Some(wo)) if ho > 0 && wo > 0 => Ok(Shape::Maps { c: out, h: ho, w: wo }),
                    _ => Err(format!("a {k}x{k} convolution does not fit a {h} x {w} map")),
                }
            }
            (Layer::MaxPool, Shape::Maps { c, h, w }) => {
                if h < 2 || w < 2 {
                    Err(format!("a 2x2 pool does not fit a {h} x {w} map"))
                } else {
                    Ok(Shape::Maps { c, h: h / 2, w: w / 2 })
                }
            }
            (Layer::GlobalAvgPool, Shape::Maps { c, .. }) => Ok(Shape::Vector(c)),
            (Layer::Flatten, s) => Ok(Shape::Vector(s.size())),
            (Layer::Relu, s) => Ok(s),
            (Layer::Dense { out }, Shape::Vector(_)) => Ok(Shape::Vector(out)),
            (l, s) => Err(format!("{} cannot take a {} input", l.name(), s.text())),
        }
    }

    /// Weights and biases.
    pub fn params(self, input: Shape) -> u64 {
        match (self, input) {
            (Layer::Conv { out, k, .. }, Shape::Maps { c, .. }) => (out * c * k * k + out) as u64,
            (Layer::Dense { out }, Shape::Vector(n)) => (out * n + out) as u64,
            _ => 0,
        }
    }

    /// Multiply-adds per input.
    pub fn macs(self, input: Shape, output: Shape) -> u64 {
        match (self, input, output) {
            (Layer::Conv { k, .. }, Shape::Maps { c, .. }, Shape::Maps { c: oc, h, w }) => (oc * h * w * c * k * k) as u64,
            (Layer::Dense { out }, Shape::Vector(n), _) => (out * n) as u64,
            _ => 0,
        }
    }
}

/// A drafted network: its layers, the shape after each, and its numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Net {
    pub input: Shape,
    pub layers: Vec<Layer>,
    pub shapes: Vec<Shape>,
    pub params: u64,
    pub macs: u64,
    /// how many input pixels the last feature map sees (side), if it has maps
    pub receptive: Option<usize>,
    /// the smallest feature map before the head (side)
    pub smallest_map: Option<usize>,
}

impl Net {
    /// Shapes through every layer, or the first layer that cannot fit.
    pub fn build(input: Shape, layers: Vec<Layer>) -> Result<Net, String> {
        let mut shapes = Vec::new();
        let (mut s, mut params, mut macs) = (input, 0, 0);
        let (mut rf, mut jump, mut smallest, mut any_maps) = (1usize, 1usize, usize::MAX, false);
        for l in &layers {
            let o = l.output(s)?;
            params += l.params(s);
            macs += l.macs(s, o);
            match *l {
                Layer::Conv { k, stride, .. } => {
                    rf += (k - 1) * jump;
                    jump *= stride;
                    any_maps = true;
                }
                Layer::MaxPool => {
                    rf += jump;
                    jump *= 2;
                }
                _ => {}
            }
            if let Shape::Maps { h, w, .. } = o {
                smallest = smallest.min(h.min(w));
            }
            shapes.push(o);
            s = o;
        }
        Ok(Net {
            input,
            layers,
            shapes,
            params,
            macs,
            receptive: any_maps.then_some(rf),
            smallest_map: (smallest != usize::MAX).then_some(smallest),
        })
    }

    pub fn output(&self) -> Shape {
        *self.shapes.last().unwrap_or(&self.input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_params_and_receptive_field_add_up() {
        let net = Net::build(
            Shape::Maps { c: 1, h: 28, w: 28 },
            vec![
                Layer::Conv { out: 8, k: 3, stride: 1 },
                Layer::Relu,
                Layer::MaxPool,
                Layer::Conv { out: 16, k: 3, stride: 1 },
                Layer::Relu,
                Layer::MaxPool,
                Layer::GlobalAvgPool,
                Layer::Dense { out: 10 },
            ],
        )
        .unwrap();
        assert_eq!(net.shapes[2], Shape::Maps { c: 8, h: 14, w: 14 });
        assert_eq!(net.output(), Shape::Vector(10));
        // 8*1*9+8 + 16*8*9+16 + 10*16+10
        assert_eq!(net.params, 80 + 1168 + 170);
        assert_eq!(net.macs, (8 * 28 * 28 * 9 + 16 * 14 * 14 * 72 + 160) as u64);
        // 1 +2 (conv) +1 (pool) +2*2 (conv) +2 (pool)
        assert_eq!(net.receptive, Some(10));
    }

    #[test]
    fn a_dense_layer_on_maps_is_refused() {
        let e = Net::build(Shape::Maps { c: 1, h: 28, w: 28 }, vec![Layer::Dense { out: 10 }]).unwrap_err();
        assert!(e.contains("cannot take"));
    }
}
