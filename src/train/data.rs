//! The task's images and labels, read from the IDX files (gzipped) in the
//! dataset's folder: train-images-idx3-ubyte.gz and its three siblings.

use flate2::read::GzDecoder;
use std::io::Read;
use std::path::Path;

pub struct Split {
    /// pixels 0..1, row after row, one image after another
    pub x: Vec<f32>,
    pub y: Vec<u8>,
    pub n: usize,
}

pub struct Data {
    pub train: Split,
    pub test: Split,
    pub height: usize,
    pub width: usize,
}

fn read_gz(path: &Path) -> Result<Vec<u8>, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e} (fetch the data with scripts/fetch-data.sh)", path.display()))?;
    let mut out = Vec::new();
    GzDecoder::new(f).read_to_end(&mut out).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(out)
}

fn be32(b: &[u8], at: usize) -> usize {
    u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize
}

fn split(dir: &Path, prefix: &str) -> Result<(Split, usize, usize), String> {
    let img = read_gz(&dir.join(format!("{prefix}-images-idx3-ubyte.gz")))?;
    let lab = read_gz(&dir.join(format!("{prefix}-labels-idx1-ubyte.gz")))?;
    if be32(&img, 0) != 2051 || be32(&lab, 0) != 2049 {
        return Err(format!("{}: not IDX image and label files", dir.display()));
    }
    let (n, h, w) = (be32(&img, 4), be32(&img, 8), be32(&img, 12));
    if be32(&lab, 4) != n || img.len() < 16 + n * h * w || lab.len() < 8 + n {
        return Err(format!("{}: images and labels do not match", dir.display()));
    }
    let x = img[16..16 + n * h * w].iter().map(|&p| p as f32 / 255.0).collect();
    let y = lab[8..8 + n].to_vec();
    Ok((Split { x, y, n }, h, w))
}

pub fn load(dir: &Path) -> Result<Data, String> {
    let (train, height, width) = split(dir, "train")?;
    let (test, h2, w2) = split(dir, "t10k")?;
    if (h2, w2) != (height, width) {
        return Err("train and test images differ in size".into());
    }
    Ok(Data { train, test, height, width })
}
