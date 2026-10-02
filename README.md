# Neuras

**Describe a neural network in plain words and get a design. Every layer is explained, every shape is checked, and the design is proved by training it.**

Neuras is a HotMotor engine, built the same way as FeelRight, Senne, Aras and Nuome, pointed at neural network design. No model runs while it designs: rules decide, and the same sentence always gives the same design. Every layer traces back to a rule and to the words that asked for it.

Neuras does not replace learning. Training still finds the weights. Neuras does the part around that, which can be computed exactly:
- the shapes through every layer
- the parameter and work budgets
- how far each output sees
- which design trades accuracy, size and speed the way the sentence asked

Then it trains what it designed, so the design can be tested against its promise.

```
$ neuras "make a network that recognises handwritten digits" --train
task: handwritten digits (MNIST): 28 x 28 x 1 images, 10 classes   <- "handwritten digits"

decisions:
  family      cnn      a convolutional network: small shared filters, then a classifier head
  depth       three    3 convolution blocks, each halving the maps
  width       medium   medium channels, doubling each block
  downsample  maxpool  a 2x2 max pool after each block
  head        gap      global average pooling, then one dense layer to the classes

layers:
   #  layer                            output               params  multiply-adds
   1  conv 3x3, 16 channels            16 x 28 x 28            160        112,896
   3  max pool 2x2                     16 x 14 x 14
   4  conv 3x3, 32 channels            32 x 14 x 14          4,640        903,168
   ...
  11  dense, 10 units                  10                      650            640
  total: 23,946 parameters (95.8 kB as f32), 1,919,872 multiply-adds per image, receptive field 22 x 22

checks:
  ok    receptive field  each last-block output sees 22 x 22 pixels of 28 x 28 (want at least 14 before averaging)
  ...
promise: at least 97.1% accuracy on the mnist test images it never trains on

finalists:
  1. family=cnn depth=two width=medium downsample=maxpool head=gap    9.74    5,130 params  fails receptive field
  ...
  5. family=cnn depth=three width=medium downsample=maxpool head=gap  9.68   23,946 params  <- chosen

training on handwritten digits (MNIST) (3 epochs, batch 64, Adam 0.001, seed 7):
  epoch 1: loss 0.4452, train accuracy 87.16%, 28.8 s
  epoch 2: loss 0.1347, train accuracy 95.98%, 28.5 s
  epoch 3: loss 0.0994, train accuracy 96.97%, 28.3 s

test accuracy: 97.89% on 10000 unseen images (trained on 60000 images)
  ok    promise           at least 97.1%: kept
```

The two-block designs score higher, but the checks refuse them: their last outputs see only 10 x 10 pixels before averaging. That is how a rule-based engine avoids a plausible-looking network that cannot work.

## What v0 does

| | |
|---|---|
| **tasks** | `handwritten digits` (MNIST) and `clothing images` (Fashion-MNIST), 28 x 28 grayscale, 10 classes |
| **families** | convolutional networks (1–3 blocks, 8–64 channels, max pool or strided, global-average or flattened head) and multilayer perceptrons (1–3 hidden layers of 64–256 units) |
| **goals** | `small`, `tiny`, `compact` (size); `fast`, `phone`, `real time` (speed); `accurate`, `best` (accuracy); `simple` |
| **budgets** | `under 50k parameters`, `at most 1 million operations` |
| **pins** | `mlp`, `cnn`, `shallow`, `deep`, `wide`, `narrow`, `strided`, `max pooling`, `global average pooling` |
| **checks** | shapes through every layer; the head matches the classes; no feature map below 2 x 2; receptive field at least half the image before averaging; the budgets |
| **outputs** | the report (`report.txt`), the design as PyTorch (`model.py`), and with `--train` the trained weights (`weights.bin`, loadable into `model.py` with `load_neuras`) |

Results from v0 (3 epochs, seed 7, plain Rust on a 12-core CPU):

| sentence | design | params | promise | test accuracy |
|---|---|---|---|---|
| make a network that recognises handwritten digits | cnn, 3 blocks, 16–64 channels, max pool, average head | 23,946 | 97.1% | **97.89%** |
| a tiny fast network that reads handwritten digits, under 10k parameters | cnn, 3 blocks, 8–32 channels, strided, average head | 6,218 | 92.1% | **93.52%** |
| an accurate classifier for clothing images | cnn, 3 blocks, 32–128 channels, max pool, average head | 104,202 | 88.0% | **90.55%** |
| an mlp that recognises clothing | mlp, 3 hidden layers of 128 | 118,282 | 84.0% | **86.50%** |

## How it works

The architecture is the same as the other HotMotor engines:

1. **Lexicon** (`src/lexicon.rs`): a closed vocabulary. An unknown word is an error with a "did you mean" hint. It is never guessed.
2. **Parser** (`src/parser.rs`): the task, the budgets, the goals and any pins. Each one keeps the words it came from.
3. **Rules** (`src/rules/`): one decision per file (family, depth, width, downsample, head). Each variant is scored on accuracy, size, speed and simplicity in `rules.toml`. The sentence's goals multiply the weights, and a pin leaves only its variant.
4. **Search** (`src/search.rs`): a beam over the decisions. The finalists are drafted (`src/draft.rs`) and checked (`src/checks.rs`), and the best one that passes every check wins.
5. **Proof** (`src/train/`): the network trained in plain Rust, with forward and backward passes for every layer, Adam, and He initialisation from a fixed seed. Each batch is split into a fixed number of chunks, one thread each, and the chunks are summed in order. The same design therefore trains to byte-identical weights on any machine. A test checks every layer's gradients against finite differences.

Every number lives in `rules.toml`: axis weights, variant scores, channel and unit counts, check thresholds, the promises and the training settings. Change a number there, not in code.

The promise is set before training. It comes from the family and size of the network, and the table is calibrated against Neuras's own runs (see the comment in `rules.toml`). The report then shows what was promised next to what was delivered. A design that misses its promise is reported as `FAIL`, not hidden.

## Usage

```
sh scripts/fetch-data.sh                     # once: MNIST and Fashion-MNIST (~30 MB) into data/
cargo build --release
neuras "a small fast network that recognises handwritten digits, under 50k parameters"
neuras "an accurate classifier for clothing images" --train
neuras "recognise digits" --train --epochs 1 --samples 10000   # a quick run
neuras --vocabulary
neuras "..." --rules my_rules.toml --out out/mine
```

`cargo test` runs the unit tests. They cover the lexicon, the parser, shapes and parameter counts, the rules (one test where each applies and one where it doesn't), the search (the same sentence always wins the same design, a tight budget gets a smaller network, an impossible budget says why), the code generation, and the gradient check.

## Not in v0

- tasks other than the two 28 x 28 image sets: no colour images, text or sequences yet
- batch normalisation, dropout, residual connections, attention
- a learning-rate schedule, augmentation, early stopping
- the promise is a rule of thumb per family and size, not a prediction from the design itself

## License

MIT. Copyright (c) 2026 Joose Hotari.
