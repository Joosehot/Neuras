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
    /// Search by training: every allowed design in [space] runs a tournament
    /// on held-out images, and the winner is trained in full and tested
    #[arg(long)]
    search: bool,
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
    if let Some(e) = cli.epochs {
        d.plan.epochs = e;
    }
    let epochs = d.plan.epochs;
    let (mut text, net, promise_from) = if cli.search {
        let mut text = neuras::report::request(&d.spec, &d.title);
        print!("{text}");
        let r = neuras::tournament::run(&d.spec, &cfg, |line| println!("{line}")).map_err(|e| anyhow!(e))?;
        let board = neuras::tournament::report(&r);
        print!("{board}");
        text.push_str(&board);
        let w = &r.winner;
        // the winner learns at the rate it won with (a cosine starts there)
        d.plan.peak = w.candidate.lr;
        // the promise is measured, not a rule of thumb: what it reached on
        // the held-out images after one short pass
        d.promise = *w.scores.last().expect("the winner ran every rung");
        let layers = neuras::report::layers(&w.net);
        print!("{layers}");
        text.push_str(&layers);
        (text, w.net.clone(), "its held-out accuracy at the last rung")
    } else {
        let text = neuras::report::design(&d);
        print!("{text}");
        (text, d.outcome.winner.net.as_ref().expect("the winner drafted").clone(), "rules.toml [promise]")
    };
    std::fs::create_dir_all(&cli.out)?;
    std::fs::write(cli.out.join("model.py"), neuras::codegen::pytorch(&net, &sentence, &d.title))?;
    if d.spec.dataset == "chess" && cli.train {
        let ds = &cfg.datasets[&d.spec.dataset];
        let samples = cli.samples.unwrap_or(cfg.train.samples);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(&ds.dir);
        let head = format!("\ntraining on {} ({} epochs, batch {}, Adam cosine from {}, seed {}):", ds.title, epochs, cfg.train.batch, d.plan.peak, cfg.train.seed);
        println!("{head}");
        text.push_str(&head);
        text.push('\n');
        let t = neuras::train::rules::train(&net, &dir, &cfg, epochs, samples, d.plan.peak, |line| println!("{line}")).map_err(|e| anyhow!(e))?;
        for l in &t.log {
            text.push_str(l);
            text.push('\n');
        }
        let r = neuras::train::rules::report(&t.test);
        print!("{r}");
        text.push_str(&r);
        std::fs::write(cli.out.join("weights.bin"), neuras::codegen::weights(&t.model.params))?;
        std::fs::write(cli.out.join("net.txt"), net.layers.iter().map(|l| format!("{l:?}\n")).collect::<String>())?;
        std::fs::write(cli.out.join("report.txt"), &text)?;
        println!("\nwrote {}", cli.out.display());
        return Ok(());
    }
    if cli.train || cli.search {
        let ds = &cfg.datasets[&d.spec.dataset];
        let samples = cli.samples.unwrap_or(cfg.train.samples);
        let p = &d.plan;
        let head = format!(
            "\ntraining on {} ({} epochs, batch {}, Adam {} {}{}, seed {}):",
            ds.title,
            epochs,
            cfg.train.batch,
            if p.cosine { "cosine from" } else { "at" },
            p.peak,
            if p.shift > 0 { format!(", shifts up to {} px", p.shift) } else { String::new() },
            cfg.train.seed
        );
        println!("{head}");
        text.push_str(&head);
        text.push('\n');
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(&ds.dir);
        let mut log = String::new();
        let t = neuras::train::train(&net, &dir, d.spec.classes, &cfg, &neuras::train::Options { plan: d.plan.clone(), samples }, |line| {
            println!("{line}");
            log.push_str(line);
            log.push('\n');
        })
        .map_err(|e| anyhow!(e))?;
        text.push_str(&log);
        let mut out = String::new();
        let kept = t.test_accuracy >= d.promise;
        out.push_str(&format!(
            "\ntest accuracy: {:.2}% on {} unseen images (trained on {} images)\n  {}  promise           at least {:.2}% ({promise_from}): {}\n",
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
