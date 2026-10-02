//! neuras: a neural network designed from a sentence.
//!
//!   neuras "a small network that recognises handwritten digits"
//!   neuras "an accurate classifier for clothing images" --train
//!
//! Prints the design and writes report.txt and model.py (PyTorch) to --out;
//! with --train it also trains the design on its task, prints the test
//! accuracy against the design's promise, and writes weights.bin.

use anyhow::{anyhow, Result};
use clap::Parser;
use neuras::config::Config;
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about = "Neuras: a neural network designed from a sentence, checked, and proved by training it")]
struct Cli {
    sentence: Option<String>,
    /// Train the design on its task and check it keeps its promise
    #[arg(long)]
    train: bool,
    /// Epochs to train (default: rules.toml [train])
    #[arg(long)]
    epochs: Option<usize>,
    /// Training images to use (0 = all; default: rules.toml [train])
    #[arg(long)]
    samples: Option<usize>,
    #[arg(long, default_value = "out")]
    out: PathBuf,
    /// Rules file (default: the built-in rules.toml)
    #[arg(long)]
    rules: Option<PathBuf>,
    /// Every word Neuras knows
    #[arg(long)]
    vocabulary: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.vocabulary {
        println!("{}", neuras::lexicon::vocabulary().join("\n"));
        return Ok(());
    }
    let cfg = match &cli.rules {
        Some(p) => Config::load(p)?,
        None => Config::builtin(),
    };
    let sentence = cli.sentence.ok_or_else(|| anyhow!("say what the network should do, as in: neuras \"a small network that recognises handwritten digits\""))?;
    let mut d = neuras::design(&sentence, &cfg).map_err(|e| anyhow!(e.join("\n")))?;
    let epochs = cli.epochs.unwrap_or(cfg.train.epochs);
    d.epochs = epochs;
    let mut text = neuras::report::design(&d);
    print!("{text}");
    std::fs::create_dir_all(&cli.out)?;
    let net = d.outcome.winner.net.as_ref().expect("the winner drafted").clone();
    std::fs::write(cli.out.join("model.py"), neuras::codegen::pytorch(&net, &sentence, &d.title))?;
    if cli.train {
        let ds = &cfg.datasets[&d.spec.dataset];
        let samples = cli.samples.unwrap_or(cfg.train.samples);
        let head = format!("\ntraining on {} ({} epochs, batch {}, Adam {}, seed {}):", ds.title, epochs, cfg.train.batch, cfg.train.learning_rate, cfg.train.seed);
        println!("{head}");
        text.push_str(&head);
        text.push('\n');
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(&ds.dir);
        let mut log = String::new();
        let t = neuras::train::train(&net, &dir, d.spec.classes, &cfg, &neuras::train::Options { epochs, samples }, |line| {
            println!("{line}");
            log.push_str(line);
            log.push('\n');
        })
        .map_err(|e| anyhow!(e))?;
        text.push_str(&log);
        let mut out = String::new();
        let kept = t.test_accuracy >= d.promise;
        out.push_str(&format!(
            "\ntest accuracy: {:.2}% on {} unseen images (trained on {} images)\n  {}  promise           at least {:.1}%: {}\n",
            t.test_accuracy * 100.0,
            t.per_class.iter().map(|c| c.1).sum::<usize>(),
            t.samples,
            if kept { "ok  " } else { "FAIL" },
            d.promise * 100.0,
            if kept { "kept" } else { "not kept" }
        ));
        out.push_str("per class:\n");
        for (i, (right, all)) in t.per_class.iter().enumerate() {
            out.push_str(&format!("  {:<12} {:>6.2}%  ({right}/{all})\n", ds.labels[i], *right as f64 * 100.0 / (*all).max(1) as f64));
        }
        if !t.confusions.is_empty() {
            out.push_str(&format!(
                "most confused: {}\n",
                t.confusions.iter().map(|(a, b, n)| format!("{} as {} ({n})", ds.labels[*a], ds.labels[*b])).collect::<Vec<_>>().join(", ")
            ));
        }
        print!("{out}");
        text.push_str(&out);
        std::fs::write(cli.out.join("weights.bin"), neuras::codegen::weights(&t.model.params))?;
    }
    std::fs::write(cli.out.join("report.txt"), &text)?;
    println!("\nwrote {}", cli.out.display());
    Ok(())
}
