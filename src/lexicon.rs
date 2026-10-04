//! The closed vocabulary: a sentence becomes tokens. A word Neuras does
//! not know is an error with a hint, never a guess.

/// What a goal word asks to weigh more.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Goal {
    Accuracy,
    Size,
    Speed,
    Simplicity,
}

impl Goal {
    pub fn name(self) -> &'static str {
        match self {
            Goal::Accuracy => "accuracy",
            Goal::Size => "size",
            Goal::Speed => "speed",
            Goal::Simplicity => "simplicity",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    /// classify, recognise, tell apart
    Task,
    /// the thing to build: network, model, classifier
    Subject,
    /// a known task's data, by its key in [datasets]
    Data(&'static str),
    /// a design choice fixed by a word: (decision, variant)
    Pin(&'static str, &'static str),
    Goal(Goal),
    /// under, at most, less than
    Under,
    Num(f64),
    /// thousand, million
    Scale(f64),
    Params,
    Flops,
    /// a word that only reads well: a, the, for
    Filler,
    Unknown(String),
}

/// Phrases, longest first wins at each position.
const PHRASES: &[(&str, Tok)] = &[
    // the task
    ("tell apart", Tok::Task),
    ("tells apart", Tok::Task),
    ("recognises", Tok::Task),
    ("recognizes", Tok::Task),
    ("recognise", Tok::Task),
    ("recognize", Tok::Task),
    ("classifies", Tok::Task),
    ("classify", Tok::Task),
    ("identifies", Tok::Task),
    ("identify", Tok::Task),
    ("reads", Tok::Task),
    ("read", Tok::Task),
    ("sorts", Tok::Task),
    ("sort", Tok::Task),
    // what is built
    ("neural network", Tok::Subject),
    ("neural net", Tok::Subject),
    ("network", Tok::Subject),
    ("net", Tok::Subject),
    ("model", Tok::Subject),
    ("classifier", Tok::Subject),
    // the data
    ("handwritten digits", Tok::Data("mnist")),
    ("handwritten numbers", Tok::Data("mnist")),
    ("digits", Tok::Data("mnist")),
    ("digit", Tok::Data("mnist")),
    ("mnist", Tok::Data("mnist")),
    ("fashion mnist", Tok::Data("fashion")),
    ("clothing", Tok::Data("fashion")),
    ("clothes", Tok::Data("fashion")),
    ("garments", Tok::Data("fashion")),
    ("fashion", Tok::Data("fashion")),
    ("rules of chess", Tok::Data("chess")),
    ("chess rules", Tok::Data("chess")),
    ("chess", Tok::Data("chess")),
    // design choices named outright
    ("multilayer perceptron", Tok::Pin("family", "mlp")),
    ("fully connected", Tok::Pin("family", "mlp")),
    ("mlp", Tok::Pin("family", "mlp")),
    ("convolutional", Tok::Pin("family", "cnn")),
    ("convnet", Tok::Pin("family", "cnn")),
    ("cnn", Tok::Pin("family", "cnn")),
    ("shallow", Tok::Pin("depth", "one")),
    ("deep", Tok::Pin("depth", "three")),
    ("wide", Tok::Pin("width", "wide")),
    ("narrow", Tok::Pin("width", "narrow")),
    ("global average pooling", Tok::Pin("head", "gap")),
    ("average pooling", Tok::Pin("head", "gap")),
    ("max pooling", Tok::Pin("downsample", "maxpool")),
    ("strided convolutions", Tok::Pin("downsample", "strided")),
    ("strided", Tok::Pin("downsample", "strided")),
    ("full size", Tok::Pin("downsample", "none")),
    ("no pooling", Tok::Pin("downsample", "none")),
    ("flattened", Tok::Pin("head", "flatten")),
    // goals
    ("high accuracy", Tok::Goal(Goal::Accuracy)),
    ("accurate", Tok::Goal(Goal::Accuracy)),
    ("precise", Tok::Goal(Goal::Accuracy)),
    ("best", Tok::Goal(Goal::Accuracy)),
    ("lightweight", Tok::Goal(Goal::Size)),
    ("compact", Tok::Goal(Goal::Size)),
    ("small", Tok::Goal(Goal::Size)),
    ("tiny", Tok::Goal(Goal::Size)),
    ("little", Tok::Goal(Goal::Size)),
    ("real time", Tok::Goal(Goal::Speed)),
    ("realtime", Tok::Goal(Goal::Speed)),
    ("embedded", Tok::Goal(Goal::Speed)),
    ("mobile", Tok::Goal(Goal::Speed)),
    ("phone", Tok::Goal(Goal::Speed)),
    ("quick", Tok::Goal(Goal::Speed)),
    ("fast", Tok::Goal(Goal::Speed)),
    ("simple", Tok::Goal(Goal::Simplicity)),
    ("simply", Tok::Goal(Goal::Simplicity)),
    // budgets
    ("no more than", Tok::Under),
    ("fewer than", Tok::Under),
    ("less than", Tok::Under),
    ("at most", Tok::Under),
    ("under", Tok::Under),
    ("below", Tok::Under),
    ("within", Tok::Under),
    ("max", Tok::Under),
    ("thousand", Tok::Scale(1e3)),
    ("million", Tok::Scale(1e6)),
    ("k", Tok::Scale(1e3)),
    ("m", Tok::Scale(1e6)),
    ("parameters", Tok::Params),
    ("parameter", Tok::Params),
    ("params", Tok::Params),
    ("weights", Tok::Params),
    ("multiply adds", Tok::Flops),
    ("operations", Tok::Flops),
    ("flops", Tok::Flops),
    ("macs", Tok::Flops),
    // filler
    ("please", Tok::Filler),
    ("make", Tok::Filler),
    ("build", Tok::Filler),
    ("design", Tok::Filler),
    ("create", Tok::Filler),
    ("train", Tok::Filler),
    ("me", Tok::Filler),
    ("an", Tok::Filler),
    ("a", Tok::Filler),
    ("the", Tok::Filler),
    ("that", Tok::Filler),
    ("which", Tok::Filler),
    ("to", Tok::Filler),
    ("for", Tok::Filler),
    ("of", Tok::Filler),
    ("with", Tok::Filler),
    ("and", Tok::Filler),
    ("on", Tok::Filler),
    ("in", Tok::Filler),
    ("it", Tok::Filler),
    ("runs", Tok::Filler),
    ("run", Tok::Filler),
    ("is", Tok::Filler),
    ("enough", Tok::Filler),
    ("images", Tok::Filler),
    ("image", Tok::Filler),
    ("pictures", Tok::Filler),
    ("photos", Tok::Filler),
    ("of clothes", Tok::Data("fashion")),
];

/// Lowercase, punctuation to spaces, `50k` to `50 k`.
pub fn normalise(s: &str) -> String {
    let mut out = String::new();
    let mut prev_digit = false;
    for ch in s.chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_alphabetic() && prev_digit {
            out.push(' ');
        }
        if c.is_ascii_alphanumeric() || c == '.' {
            out.push(c);
        } else {
            out.push(' ');
        }
        prev_digit = c.is_ascii_digit();
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The sentence as tokens, each with the words it came from.
pub fn tokenize(sentence: &str) -> Vec<(Tok, String)> {
    let norm = normalise(sentence);
    let words: Vec<&str> = norm.split(' ').filter(|w| !w.is_empty()).map(|w| w.trim_end_matches('.')).collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let mut found = None;
        for len in (1..=4).rev() {
            if i + len > words.len() {
                continue;
            }
            let phrase = words[i..i + len].join(" ");
            if let Some((_, t)) = PHRASES.iter().find(|(p, _)| *p == phrase) {
                found = Some((t.clone(), phrase, len));
                break;
            }
        }
        match found {
            Some((t, p, len)) => {
                out.push((t, p));
                i += len;
            }
            None => {
                let w = words[i];
                match w.parse::<f64>() {
                    Ok(n) => out.push((Tok::Num(n), w.to_string())),
                    Err(_) => out.push((Tok::Unknown(w.to_string()), w.to_string())),
                }
                i += 1;
            }
        }
    }
    out
}

/// Every word and phrase Neuras knows.
pub fn vocabulary() -> Vec<&'static str> {
    let mut v: Vec<&str> = PHRASES.iter().map(|(p, _)| *p).collect();
    v.sort();
    v
}

/// The known word nearest to `w`, for a hint.
pub fn nearest(w: &str) -> Option<&'static str> {
    let dist = |a: &str, b: &str| {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        let mut d: Vec<usize> = (0..=b.len()).collect();
        for i in 1..=a.len() {
            let mut prev = d[0];
            d[0] = i;
            for j in 1..=b.len() {
                let t = d[j];
                d[j] = (d[j] + 1).min(d[j - 1] + 1).min(prev + usize::from(a[i - 1] != b[j - 1]));
                prev = t;
            }
        }
        d[b.len()]
    };
    PHRASES.iter().map(|(p, _)| *p).filter(|p| !p.contains(' ')).min_by_key(|p| dist(w, p)).filter(|p| dist(w, p) <= 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(s: &str) -> Vec<Tok> {
        tokenize(s).into_iter().map(|(t, _)| t).collect()
    }

    #[test]
    fn a_budget_reads_as_number_and_scale() {
        assert_eq!(toks("under 50k parameters"), vec![Tok::Under, Tok::Num(50.0), Tok::Scale(1e3), Tok::Params]);
    }

    #[test]
    fn longest_phrase_wins() {
        assert_eq!(toks("handwritten digits"), vec![Tok::Data("mnist")]);
        assert_eq!(toks("fashion mnist"), vec![Tok::Data("fashion")]);
    }

    #[test]
    fn unknown_words_are_kept_as_unknown() {
        assert_eq!(toks("recognise cats"), vec![Tok::Task, Tok::Unknown("cats".into())]);
        assert_eq!(nearest("digts"), Some("digits"));
    }
}
