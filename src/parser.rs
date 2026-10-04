//! Tokens to a request: the task, its budgets, its goals and any design
//! choices named outright. Every part keeps the words it came from.

use crate::config::Config;
use crate::lexicon::{self, Tok};
use crate::model::Spec;
use std::collections::BTreeMap;

pub fn parse(sentence: &str, cfg: &Config) -> Result<Spec, Vec<String>> {
    let toks = lexicon::tokenize(sentence);
    let mut errors = Vec::new();
    let mut dataset: Option<(&'static str, String)> = None;
    let mut goals = Vec::new();
    let mut pins: BTreeMap<String, (String, String)> = BTreeMap::new();
    let (mut max_params, mut max_macs) = (None, None);
    let mut i = 0;
    while i < toks.len() {
        let (t, words) = &toks[i];
        match t {
            Tok::Data(d) => {
                if let Some((prev, w)) = &dataset {
                    if prev != d {
                        errors.push(format!("\"{w}\" and \"{words}\" ask for two different tasks; v0 designs one network for one task"));
                    }
                }
                dataset = Some((d, words.clone()));
            }
            Tok::Goal(g) => goals.push((*g, words.clone())),
            Tok::Pin(dec, v) => {
                if let Some((prev, w)) = pins.get(*dec) {
                    if prev != v {
                        errors.push(format!("\"{w}\" and \"{words}\" choose differently for the {dec}"));
                    }
                }
                pins.insert(dec.to_string(), (v.to_string(), words.clone()));
            }
            // [under] number [scale] params|flops
            Tok::Under | Tok::Num(_) => {
                let mut j = i;
                let mut said = Vec::new();
                if matches!(toks[j].0, Tok::Under) {
                    said.push(toks[j].1.clone());
                    j += 1;
                }
                let Some((Tok::Num(n), nw)) = toks.get(j) else {
                    errors.push(format!("\"{words}\" needs a number after it, as in \"under 50k parameters\""));
                    i += 1;
                    continue;
                };
                said.push(nw.clone());
                j += 1;
                let mut value = *n;
                if let Some((Tok::Scale(s), sw)) = toks.get(j) {
                    value *= s;
                    said.push(sw.clone());
                    j += 1;
                }
                match toks.get(j) {
                    Some((Tok::Params, pw)) => {
                        said.push(pw.clone());
                        max_params = Some((value.round() as u64, said.join(" ")));
                        j += 1;
                    }
                    Some((Tok::Flops, fw)) => {
                        said.push(fw.clone());
                        max_macs = Some((value.round() as u64, said.join(" ")));
                        j += 1;
                    }
                    _ => errors.push(format!("\"{}\": a budget of what? say parameters or operations", said.join(" "))),
                }
                i = j;
                continue;
            }
            Tok::Scale(_) | Tok::Params | Tok::Flops => errors.push(format!("\"{words}\" needs a number before it, as in \"50k parameters\"")),
            Tok::Unknown(w) => {
                let hint = lexicon::nearest(w).map_or(String::new(), |n| format!(" (did you mean \"{n}\"?)"));
                errors.push(format!("unknown word \"{w}\"{hint}; --vocabulary lists every word Neuras knows"));
            }
            Tok::Task | Tok::Subject | Tok::Filler => {}
        }
        i += 1;
    }
    let Some((key, dwords)) = dataset else {
        errors.push(format!(
            "what should the network recognise? v0 knows: {}",
            cfg.datasets.values().map(|d| d.title.as_str()).collect::<Vec<_>>().join(", ")
        ));
        return Err(errors);
    };
    if !errors.is_empty() {
        return Err(errors);
    }
    let d = cfg.datasets.get(key).ok_or_else(|| vec![format!("rules.toml has no [datasets.{key}]")])?;
    goals.sort_by(|a, b| a.0.cmp(&b.0));
    goals.dedup_by(|a, b| a.0 == b.0);
    Ok(Spec {
        sentence: sentence.to_string(),
        dataset: key.to_string(),
        dataset_words: dwords,
        height: d.height,
        width: d.width,
        channels: d.channels,
        classes: d.classes,
        per_node: d.per_node,
        max_params,
        max_macs,
        goals,
        pins,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexicon::Goal;

    #[test]
    fn a_full_request_parses() {
        let cfg = Config::builtin();
        let s = parse("make a small fast network that recognises handwritten digits, under 50k parameters", &cfg).unwrap();
        assert_eq!(s.dataset, "mnist");
        assert_eq!(s.max_params.as_ref().map(|p| p.0), Some(50_000));
        assert_eq!(s.goals.iter().map(|g| g.0).collect::<Vec<_>>(), vec![Goal::Size, Goal::Speed]);
    }

    #[test]
    fn a_request_without_a_task_explains_what_is_known() {
        let cfg = Config::builtin();
        let e = parse("make a small network", &cfg).unwrap_err();
        assert!(e[0].contains("handwritten digits"));
    }

    #[test]
    fn a_pin_and_a_budget_of_operations() {
        let cfg = Config::builtin();
        let s = parse("an mlp for clothing images with at most 1 million operations", &cfg).unwrap();
        assert_eq!(s.pins["family"].0, "mlp");
        assert_eq!(s.max_macs.as_ref().map(|p| p.0), Some(1_000_000));
    }
}
