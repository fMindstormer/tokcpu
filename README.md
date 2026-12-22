# Tokenizer CPU

[![test](https://github.com/fMindstormer/tokcpu/actions/workflows/test.yml/badge.svg)](https://github.com/fMindstormer/tokcpu/actions/workflows/test.yml)

A stock Hugging Face tokenizer that executes programs. Its merge rules select a machine transition;
decoding writes the next state. Repeating encode and decode runs the computation—without a neural
network.

The same construction provides a reference for testing tokenizer runtimes, revealing differences that
change real models’ inputs and outputs.

[![A 16-rule tokenizer adds one to 1011, one encode and one decode per step, and ends on 1100: 11 becomes 12](web/incrementer.gif)](https://fmindstormer.github.io/tokcpu/#guide)

A 16-rule tokenizer adds one to the binary number 1011 (11) and ends on 1100 (12), after 8 transitions
and 9 calls to encode and decode. In the first transition, encoding merges the head `ⓐ` with the `1`
it reads into one token, id 36; that id is the rule "write 1, move right", and decoding it prints `1ⓐ`.

[Watch one step](https://fmindstormer.github.io/tokcpu/#guide) ·
[Run Brainfuck](https://fmindstormer.github.io/tokcpu/#machines-intro) ·
[Explore runtime findings](https://fmindstormer.github.io/tokcpu/#finding) ·
[Download](https://github.com/fMindstormer/tokcpu/releases/tag/v1.0)

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("tokenizers/brainfuck")
while (nxt := tok.decode(tok.encode(tape))) != tape:
    tape = nxt
```

The tokenizer is a plain `tokenizer.json`, with no custom code and no model. The same files are on the
Hugging Face Hub as [fMindstormer/tokcpu](https://huggingface.co/fMindstormer/tokcpu), and the
[interactive page](https://fmindstormer.github.io/tokcpu/) runs them in the browser with
transformers.js.

## Why this became useful

The machines specify exactly what each tokenizer step should produce. Comparing implementations
exposed disagreements in ordinary model tokenizers. In one controlled Greek retrieval experiment,
changing only tokenizer IDs changed mBERT’s top-1 retrieval accuracy from 23.3% to 31.9%.

- **The experiment:** 900 Greek questions from [Belebele](https://huggingface.co/datasets/facebook/belebele),
  typed in capitals, each retrieving its passage among 488. Both sides use the same weights and the same
  PyTorch code; only the ids differ. With Python's ids, mBERT ranks the right passage first for 23.3% of
  the questions; with transformers.js's, 31.9%, the same as for the questions typed normally.
- **The cause:** a capital Σ at the end of a word. Python's own `str.lower()` and JavaScript's
  `toLowerCase` both follow Unicode and give ς. The Rust `tokenizers` library, which Python's
  `transformers` uses, lowercases one character at a time and gives σ. So "Python's ids" here means the
  Rust tokenizer used through Python, not Python's string lowercasing.
- **Versions:** `tokenizers` 0.23.3 and `transformers` 5.20.2 against transformers.js 4.3.1, in October
  2026; transformers.js 3.7.6 and tokenizers.js 0.2.0 give the same ids. The model and dataset revisions
  are pinned in [`tokcpu/effect.py`](tokcpu/effect.py).
- **Uncertain provenance:** which lowercasing mBERT was trained with is not known. Google's original
  BERT tokenizer gives ς on Python 3 but σ on Python 2, and it ran on both.
- **Reach:** 73 of the 444 models checked from the Hub's top 1,000 on 2026-11-29 differ this way
  (BERT-style models such as `bert-base-uncased`, all-MiniLM, BGE, E5, and CLIP). The other differences
  are on the [dashboard](https://fmindstormer.github.io/tokcpu/compat/), and the full experiment is
  under [Does a disagreement change what the model does?](#does-a-disagreement-change-what-the-model-does)
- **Changing:** tokenizers.js, which transformers.js 4 builds on, lowercases Σ to σ like the Rust library
  since 0.3.0 ([tokenizers.js#56](https://github.com/huggingface/tokenizers.js/pull/56), released
  2026-12-22). In [that day's run](https://github.com/fMindstormer/tokcpu/blob/7e26720/README.md), no model
  differed this way with it, mBERT included. So it now agrees with Python, on the side that retrieves
  worse in this experiment. transformers.js 4.3.2 still uses tokenizers.js 0.2 and gives ς, and
  transformers.js 3.x has its own tokenizer code, which the change does not touch.

**Small reproduction** (a minute; mBERT's tokenizer only, 1.7 MB, no model weights; Node 22 or later):

```
cd repro
pip install -r requirements.txt     # tokenizers 0.23.3, huggingface_hub
python sigma.py                     # Python's side, at a pinned revision of mBERT's tokenizer
npm ci && node sigma.mjs            # the same files in JavaScript, with tokenizers.js 0.2.0, the last to give ς
```

```
Python's own str.lower():               οδος
tokenizers 0.23.3 lowercasing (Rust):   οδοσ
tokenizers 0.23.3, ΟΔΟΣ:                ο ##δο ##σ   [295, 37187, 62591]
tokenizers 0.23.3, οδος (lowercase):    ο ##δος      [295, 42501]
JavaScript's toLowerCase():             οδος
tokenizers.js 0.2.0, ΟΔΟΣ:              ο ##δος      [295, 42501]
```

**Full reproduction** (about 15 minutes on a laptop CPU, plus about 900 MB of model weights; no Node):

```
pip install -r requirements.txt torch matplotlib pyarrow
python -m tokcpu effect
```

It reads the paired ids in [`effect/pairs.jsonl.gz`](effect/pairs.jsonl.gz), embeds them with the three
models at their pinned revisions, and writes [`effect/summary.md`](effect/summary.md) and the figure.
The questions-in-capitals rows of the summary should match the numbers above.

**Frozen release:** [v1.0](https://github.com/fMindstormer/tokcpu/releases/tag/v1.0) holds the
incrementer and the universal Brainfuck tokenizer with their tapes and expected results, a minimal
runner, this reproduction, and the 2026-10-19 compatibility results, with checksums. The same tokenizer
files are on the Hub at tag [`v1.0`](https://huggingface.co/fMindstormer/tokcpu/tree/v1.0).

## How one tick works

The tape is a string. Exactly one character on it is the *head*: a marker that stands for a machine
state and reads the character beside it, on its right or its left depending on the marker.

1. **Encode finds the head.** The BPE model has one merge rule for each pair the head can form with a
   cell, and no other merges. So the tape splits into single characters plus one two-character token:
   the head and the cell it reads.
2. **The id is the rule.** Each such pair has its own id, and that id stands for one Turing-machine
   rule: what to write, which way to move, which state comes next.
3. **Decode applies it.** The same id is also an *added token* whose text is the rule's output: the new
   symbol with the next head placed beside it. Decoding prints that output where the pair was. Every
   other character decodes to itself.
4. **Halting.** A halting state has no merges, so its tape decodes to itself. The loop stops when the
   tape stops changing.

A head at either end of the tape reads a blank, and its rules can grow the tape there, so the tape is
as long as the program needs.

Start the universal tokenizer's tape with a Brainfuck program written on it and the loop ends with the
program's output written there too:

```
⊢Hello World!␊┃++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.+++++++..+++.>>.<-.<.+++.------.--------.>>+.>++.▼가║⠀⠀⡈⡤⡗⠡▲⠊⊣
 └── output ──┘ └──────────────────────────────── the program ───────────────────────────────────────┘  └─ memory ─┘
```

### The catch: steps would have to be reversible

A token id decodes to exactly one string, and when the library saves a tokenizer (as `transformers`
does internally when it loads one) it keeps one string per id. If two rules wrote the same output, they
would need two added tokens with the same text, which a tokenizer cannot hold. Taken plainly, the
trick only runs machines whose every step can be undone: reversible computers.

Ordinary programs throw information away constantly. So each added token's text is the output plus a
short tag of private-use characters (U+E000 to U+E03F) that makes it unique, and the decoder has one
generic rule: a `Replace` that deletes those characters. That deletion is the only place the machine
forgets anything. The tags never reach the tape, so an added token can never match tape text when
encoding.

The ids line up because the library numbers added tokens after the model's vocabulary, in the order
they are listed. With C single characters and M windows, window k gets id C + M + k, and so does the
k-th added token. Ids C to C + M − 1 are unused; the files still save, reload and run correctly
(the tests check this).

### One pass versus the loop

A single encode is a weak computer. Cognetta and Okazaki showed that BPE tokenization is a
finite-state transduction ([Tokenization as Finite-State Transduction](https://arxiv.org/abs/2410.15696)):
one pass can only look a bounded distance ahead. One tick here rewrites just the two characters around
the head. Repeating the tick, on a tape that can grow, is what makes it Turing complete. The loop is
three lines of Python, the same way "CSS is Turing complete" demos need someone clicking.

## The ladder

| Rung | Tokenizer | Merge rules | File | Program | Ticks |
|---|---|---:|---:|---|---:|
| 1 | binary counter | 7 | 1.5 KB | counts forever | |
| 1 | 4-state busy beaver | 24 | 4 KB | itself | 107 |
| 2 | Hello World, compiled | 38,265 | 5.7 MB | Hello World | 1,194 |
| 2 | alphabet, compiled | 28,301 | 4.2 MB | alphabet | 556 |
| 2 | grid, compiled | 25,474 | 3.8 MB | grid | 477 |
| 2 | jumps, compiled | 24,173 | 3.6 MB | jumps | 531 |
| 3 | universal Brainfuck | 17,210 | 2.6 MB | Hello World | 154,137 |
| 3 | | | | alphabet | 27,053 |
| 3 | | | | grid (nested loops) | 17,474 |
| 3 | | | | jumps (skipped and nested) | 21,415 |
| 3 | | | | reverse, input `stressed` | 1,904 |

- **Rung 1, small machines** (`tokcpu/small.py`). Any Turing machine given as a table. The 4-state busy
  beaver halts after exactly 107 ticks with 13 ones on the tape, its known record.
- **Rung 2, one program per tokenizer** (`compile_program` in `tokcpu/bf.py`). A Brainfuck program
  compiles into a machine whose states are the program: each instruction is one tick. Printing leaves
  a mark at the data pointer, carries the byte left to the output and walks back to the mark.
- **Rung 3, one tokenizer for every program** (`universal` in `tokcpu/bf.py`). The program is written
  on the tape. The head carries each instruction from `▼` (the instruction pointer) to `▲` (the data
  pointer), executes it there, and walks back. Jumps scan for the matching bracket with the loop depth
  held in the state, up to 64 levels. Input waits at the right end of the tape after `¦`, and `,` takes
  its first character.

Both rungs print a byte in two trips, one per nibble. The high nibble goes left and waits before `┃`
as a circled hex digit (`⓪` to `ⓕ`); the head goes back, reads the cell again, and the low nibble
joins it. Carrying the whole byte at once would take 256 carrying states, each with a rule for every
symbol it walks over: that was 92% of the universal tokenizer's rules. Two trips take 32 states, which
cut it from 73,968 rules (11.1 MB) to 15,179 (2.3 MB) for 2% more ticks. Input (`,`) reuses the same
trips the other way: the cell becomes a hole `◌`, the high nibble of the input's first character comes
back and waits in it, and a second trip takes the character and brings the low nibble. It costs 2,031
rules.

Brainfuck details: cells are bytes that wrap; the data tape grows to the right as needed; moving left
of cell 0 stops the machine; `,` reads 0 once the input is used up, and needs the universal tokenizer.
Data cells are Braille characters (U+2800 + value), so the dots spell the byte. Printed and input bytes
appear as themselves when printable, as control pictures below 32 (`␊` is a newline), and as
U+0100 + (byte − 128) above 127.

### Clock speed

The universal tokenizer running Hello World (154,137 ticks), best of three runs on an Apple M4:

| Library | Ticks a second |
|---|---:|
| `tokenizers` 0.23 (Rust, from Python) | 25,200 |
| `transformers` 5.27 AutoTokenizer | 16,700 |
| transformers.js 4.3.2 in headless Chromium (the page) | 30,200 |

Speed does not depend on the number of rules; it falls slowly as the tape gets longer.

## Parallel ticks

One encode reads the whole tape, but a single head uses two characters of it. Two ways to use the rest:

**Several heads.** Heads that never meet each get their rule applied in the same tick, with no change to
the compiler. Two busy beavers on one tape finish together in 107 ticks.

**A block cellular automaton** (`tokcpu/blocks.py`). A stock `Split` pre-tokenizer cuts the tape into
two-character blocks before BPE runs, and every block is a merge, so one tick rewrites every block at
once. A phase mark `◦` after the left edge shifts the blocks by one character, and the edge block adds
or drops it, so the blocks alternate between two alignments (the Margolus neighbourhood) and
information can cross block boundaries.

The demo, `tokenizers/sort`, is odd-even transposition sort: each block puts its two letters in order,
and n letters are sorted after at most n ticks. It has 704 rules.

```
⊢◦thequickbrownfoxjumpsoverthelazydog⊣     tick 0
⊢◦abcdeeefghhijklmnoooopqrrsttuuvwxyz⊣     tick 30
```

The mark flips every tick, so the tape never stops changing; a run stops when the tape repeats every
two ticks. A tick costs time in proportion to the tape's length either way, so this buys throughput:
sorting 1,000 letters does about 320,000 block rewrites a second, where one head does about 10,000
rules a second on the same machine.

### Rule 110

The sorter only sorts. `tokcpu/elementary.py` compiles any of the 256 elementary cellular automata into
a block tokenizer, and one of them, [Rule 110](https://en.wikipedia.org/wiki/Rule_110), is Turing
complete ([Cook, 2004](https://www.complex-systems.com/abstracts/v15_i01_a01/)). Its tokenizer has 29
rules.

A cell's next value depends on both its neighbours, but a block holds two cells, so a generation takes
two ticks:

1. In one alignment, each cell learns the value of the other cell in its block, and becomes one of
   eight in-between symbols: `a`–`d` for a cell that knows its left neighbour, `e`–`h` for one that
   knows its right.
2. In the other alignment, each cell meets its other neighbour, knows all three values, and writes its
   new value.

Every cell updates in every generation, all within the same two encodes and decodes. The edges grow the
tape by a cell on each side every generation, as fast as anything can spread. Printing every second tick
of `tokenizers/rule110`, started from a single cell:

```
            ⊢◦·█⊣
           ⊢◦·██·⊣
          ⊢◦·███··⊣
         ⊢◦·██·█···⊣
        ⊢◦·█████····⊣
       ⊢◦·██···█·····⊣
      ⊢◦·███··██······⊣
     ⊢◦·██·█·███·······⊣
    ⊢◦·███████·█········⊣
```

Cook's construction does not start from a blank row. It needs a finite middle between two patterns that
repeat forever, one to the left and one to the right. A periodic row stays periodic and comes back to
itself after some generations, so an edge that keeps growing such a pattern needs only finitely many
states: which generation of the pattern it is at, and where along the pattern. Each state is its own edge
character, ① to ⑳ on the left and ⑴ to ⒇ on the right. On Rule 110's ether, the 14-cell background
its gliders travel on, each edge has 14 states and the tokenizer has 146 rules. `tokenizers/rule110-ether`
starts 56 random cells on the ether, and they settle into two gliders:

![Rule 110 on its ether, 300 generations computed by the tokenizer](web/rule110.png)

The picture is drawn from the tokenizer's ticks (`python -m tokcpu ca tokenizers/rule110-ether --gens 300
--shade --png web/rule110.png`). The shading is only for the picture: cells inside a run of six that
occurs in the ether are pale, so the gliders stand out. Gliders like these, and their collisions, are what
Cook's proof builds its computer from. The tokenizer can run the starting rows his construction needs;
this repository does not build one for a particular program.

Both run at about 400,000 cell updates a second, in Python and on the
[page](https://fmindstormer.github.io/tokcpu/), which compiles the tokenizer for any rule in the browser
and draws the rows as it ticks.

## Fuzzing tokenizer runtimes

The same `tokenizer.json` is re-implemented in many runtimes, and they can quietly disagree. Most
cross-checks compare two implementations on sample text, so they can tell that two disagree but not
which one is wrong. Here the machine is an independent oracle: `Machine.step` says what every tick
must give without asking any tokenizer library.

`python -m tokcpu fuzz` (`tokcpu/fuzz.py`) compiles random machines over awkward alphabets (spaces and
controls, quotes and backslashes, combining marks, characters outside the Basic Multilingual Plane)
and writes each one as several tokenizers, one per feature of the format:

- **plain**: variants the format says are equivalent (merges as `"a b"` strings, added tokens marked
  special or normalized, shuffled ids, no Fuse decoder);
- **normalizers**: Lowercase, NFC, NFD, NFKC, NFKD, Strip, Replace and a Sequence, with input noise the
  normalizer must undo (capitals, decomposed or full-width characters, padding);
- **Split pre-tokenizers**: every behaviour, with the pattern written six ways, and separators
  sprinkled on the tape; a rule may only fire if its window lies in one piece;
- **WhitespaceSplit**, with Unicode whitespace and look-alikes that are not whitespace;
- **byte fallback**: characters outside the vocab must survive as byte tokens;
- **added tokens that occur in the input**, with `lstrip` and `rstrip`.

For each feature a small model in `fuzz.py` says what a tick must give, written from the format's
documented behaviour; a test checks every model against the Rust library first. Every tokenizer then
runs in every runtime it finds: `tokenizers`, `transformers`, and, after `cd fuzz && npm install`,
transformers.js 3.8.1 and 4.3.1 and `@huggingface/tokenizers` 0.2.0 (`--node` picks the Node binary).
A disagreement is checked again in a fresh process, shrunk to a one-tick input, and kept with its
tokenizer in `build/fuzz/`.

### What it found

On Node 22, 200 machines and about 372,000 ticks: the two Python runtimes agreed with the models
everywhere. The three JavaScript runtimes disagreed in the same ways, which small probes then pinned
down (all agree with each other, so these are disagreements with the Rust library, the reference):

| | Disagreement | Runtimes |
|---|---|---|
| A | Whitespace means JavaScript's `\s`, not Unicode White_Space: U+FEFF (byte order mark) is stripped or split on, U+0085 (next line) is not. Affects WhitespaceSplit, Strip, and `lstrip`/`rstrip` of added tokens | all three |
| B | A Split with a `String` pattern and behaviour `Removed` keeps the separator (the same pattern as a `Regex` works) | all three |
| C | A Split with `invert: true` is wrong for every behaviour but `Removed` | all three |
| D | A character missing from the vocab, with no `unk_token`: Rust drops it before merging, so `aßb` becomes `ab`; JavaScript merges around it and gives `a`, `b` | 4.3.1, tokenizers.js; 3.7.6 emits a `null` id and crashes in decode |
| E | An added token's `id`: Rust ignores it and numbers added tokens after the vocab; JavaScript uses it, so the same file gives the model different ids | all three |
| F | The Oniguruma escape `\x{B6}` in a regex fails to load | 3.7.6 (fixed in 4.3.1) |

C, D and E came from probes rather than the fuzzer's own features; adding them as features is next.
Going by its code, tokenizers.js 0.3.0 (2026-12-22) fixes A to D but not E. The fuzzer still runs 0.2.0
and has not tested it.

On Node 24 and 25 and in Chrome 139 there is one more, below all of them: V8's `JSON.parse` can misread
an escaped key, such as a vocab entry `"`, after an earlier parse in the same process, so the token
silently disappears. It is a known V8 bug ([nodejs/node#63785](https://github.com/nodejs/node/issues/63785)),
fixed in V8 and awaiting a Node 24 backport ([nodejs/node#66542](https://github.com/nodejs/node/pull/66542)).
Six popular Hub tokenizers loaded one after another in Node 24 came through intact.

### Real tokenizers

The fuzzer's tokenizers are built to be awkward. To see what reaches real models, `python -m tokcpu
check <repo>...` (`tokcpu/compat.py`) runs Hub tokenizers through the same three JavaScript runtimes on 42
texts (everyday text, 15 languages and scripts, Unicode edge cases, stress cases), and compares their ids
and decoded text with Python. Python has two references: `tokenizers` reading the file as written, and
`transformers`' AutoTokenizer, which adds model-specific behaviour (CLIP's decode turns `</w>` into
spaces). A difference counts only if JavaScript differs from both, or from the only one that loads the
model; where they disagree with each other, JavaScript always sides with one of them.

`python -m tokcpu compat --top 1000` does this for the most-downloaded models, once per distinct
`tokenizer.json`. On 2026-11-29, on Node 22 against `transformers` 5.24 and `tokenizers` 0.23, 444 of the
top 1,000 models had a tokenizer.json (202 distinct files), not counting 14 gated ones. In transformers.js
4.3.2 and tokenizers.js 0.2.0, 328 of the 444 matched Python on every text; transformers.js 3.8.1 matched
on 323. Weighted by downloads, the share that matched everywhere was 51%, because the popular BERT-style
models differ on one rare character. For 62 models, with 35% of the downloads, it is the only difference:

| Cause | Models (transformers.js 4) | What happens |
|---|---|---|
| Final sigma | 73 | Lowercasing a capital Σ at the end of a word gives ς in JavaScript (`toLowerCase` is context-sensitive) and σ in Python. 62 BERT-style WordPiece models (`bert-base-uncased`, `all-MiniLM-L6-v2`, the BGE and E5 families) and 11 CLIP models. tokenizers.js gives σ since 0.3.0 ([#56](https://github.com/huggingface/tokenizers.js/pull/56)) |
| Whitespace (A above) | 41 | U+FEFF and U+0085 |
| Other | 8 | Arabic-Indic digits in a ByteLevel split, runs of spaces in Metaspace, a zero-width joiner in a Precompiled normalizer, and others |
| Byte fallback ignored | 5 | A Unigram model's `byte_fallback` is not applied, so characters outside the vocab become `<unk>` ([tokenizers.js#26](https://github.com/huggingface/tokenizers.js/issues/26)); SigLIP and ruri-v3 lose German, Chinese and emoji this way |
| Throws | 3 | Decoding an empty list of ids throws instead of returning "" |
| Cannot load | 1 | An `Nmt` normalizer, which none of the JavaScript runtimes implements |

On everyday text, only those five byte-fallback models and four others differ. transformers.js 3.7.6
also drops the leading `▁` of Metaspace tokenizers with `prepend_scheme: "first"` (11 models). 4.x fixed
this, and so did 3.8.1: in the [2026-11-20 run](https://github.com/fMindstormer/tokcpu/blob/4fd2713/README.md),
the cause is gone and Mistral-7B-Instruct v0.2 and v0.3 now match.

**tokenizers.js 0.3.0**, released on 2026-12-22, fixes most of this. In
[that day's run](https://github.com/fMindstormer/tokcpu/blob/7e26720/README.md), it matched Python on every
text for 368 of the 375 models checked, 99% weighted by downloads. transformers.js 4.3.2, which still uses
tokenizers.js 0.2, matched on 272, or 49%. Final sigma, whitespace and byte fallback no longer show up. Of
the seven models left, three throw on an empty list of ids, one cannot load, and three differ in other
ways. One of those is E above in a real model:
[deepset-mxbai-embed-de-large-v1](https://huggingface.co/mixedbread-ai/deepset-mxbai-embed-de-large-v1)
writes 250001 as the id of `<mask>`, and JavaScript uses it, though the model has only 178,885 embeddings.

The results are on a [dashboard](https://fmindstormer.github.io/tokcpu/compat/), and `--out` keeps them
as JSON. The run takes about ten minutes and resumes where it stopped.

**Your own tokenizer.** Before you ship a tokenizer to the browser, check it (after `cd fuzz && npm
install`, on Node 22):

```
python -m tokcpu check your-name/your-model          # a Hub repo; private ones need `hf auth login`
python -m tokcpu check path/to/folder                # or a folder holding tokenizer.json
```

For each runtime, it lists every text where the ids or the decoded text differ from Python, with the
tokens around the first difference and a guess at the cause. It exits with 1 when a runtime differs from
both Python references or cannot load the tokenizer, so it can run in CI. `--runtimes swift` (or
`js,swift`) checks [swift-transformers](#swift-transformers) instead of, or as well as, the JavaScript
runtimes.

**New releases.** [`.github/workflows/compat.yml`](.github/workflows/compat.yml) checks every day for a
new release of transformers.js, tokenizers.js, `transformers` or `tokenizers`. When there is one, or the
last run is four weeks old, it runs the top 1,000 again with the latest of each. The results go on the
[`compat-results`](../../tree/compat-results) branch, and its README lists the models that changed since
the run before. To get the same summary locally, run `python -m tokcpu report results.json --previous
old.json`.

### swift-transformers

[swift-transformers](https://github.com/huggingface/swift-transformers) is Hugging Face's Swift
re-implementation of tokenizer.json; its `Tokenizers` module is what MLX Swift uses on Apple devices.
`--runtimes swift` adds it to `check` and `compat` (`--runtimes js,swift` runs all four), through a small
bridge in `fuzz/swift` pinned to swift-transformers 1.4.0. It needs Swift 5.9 or later on macOS 13 or later:

```
swift build -c release --package-path fuzz/swift     # the first build fetches about 65 MB, about 7 CPU-minutes
python -m tokcpu check --runtimes swift google-bert/bert-base-uncased
```

On 2026-12-12, 53 of the 100 most-downloaded models had a tokenizer.json (38 distinct files). Against the
JavaScript runtimes' results for the same models in the 2026-12-11 run:

| Runtime | Same | Differs | Cannot load | Same, by downloads |
|---|---|---|---|---|
| swift-transformers 1.4.0 | 34 | 10 | 9 | 42% |
| transformers.js 3.8.1 and 4.3.2, tokenizers.js 0.2.0 | 30 | 23 | 0 | 38% |

swift-transformers differs in other places than the JavaScript runtimes. Where they differ (final sigma,
U+FEFF, U+0085), it agrees with Python in every model it loads, and every byte-level BPE model it loads,
Gemma 4 and every Unigram model it loads match Python on all 42 texts. Its own differences:

| Cause | Models | What happens |
|---|---|---|
| Cannot load | 9 | It picks its model from the class named in tokenizer_config.json, not from tokenizer.json, so it refuses CLIP, MPNet and Florence-2, and repos that name no class (faster-whisper, chatterbox). A config that names a BPE class over a Unigram tokenizer takes the process down |
| Controls kept | 10 | Every BERT-style WordPiece model: clean_text keeps the control, format and private-use characters Python deletes, so `bell\x07` becomes `[UNK]` |
| `##` kept before a mark | 10 | The same models: decoding keeps the `##` of a piece that starts with a vowel sign, so Hindi comes back as `ह ##ि` |

Mistral's tokenizer (v0.3, outside the top 100) differs too: swift-transformers ignores Metaspace's
`split: false`, so a run of spaces becomes one `▁` per space. One of the nine that cannot load is
`compat`'s doing: it checks each distinct tokenizer.json once, with the first repo's tokenizer_config.json,
so roberta-base was loaded with Florence-2's. swift-transformers does its regexes and much of its Unicode
work in Foundation, so another macOS could answer differently. Every difference, with a repro, is in
[notes/swift-transformers.md](notes/swift-transformers.md). The two kinds of runtime have not yet run side
by side on one machine, and CI runs only the JavaScript ones.

### llama.cpp and GGUF

llama.cpp, and what is built on it (Ollama, LM Studio, llama-cpp-python), never reads tokenizer.json. A
converter copies the vocabulary into the GGUF file once, along with a guess at which pre-tokenizer it
needs, and llama.cpp's own code does the rest. `python -m tokcpu gguf` (`tokcpu/gguf.py`) checks the
most-downloaded GGUF repos against the models they were made from, using each repo's
`base_model:quantized:` tag. It runs on the same 42 texts with the same two Python references. It reads
only the start of each GGUF (the header holds the vocabulary, about 8 MB for Llama 3.2) and runs it in an
installed llama.cpp through a small C helper (`fuzz/llama_tok.c`, built on first use; `brew install
llama.cpp`).

```
python -m tokcpu gguf bartowski/Qwen2.5-32B-Instruct-GGUF     # one repo, printed
python -m tokcpu gguf --top 300 --out build/gguf/results.json  # the campaign; `report` reads it too
```

In October 2026, with llama.cpp 0.7.0, 192 of the top 300 GGUF repos could be checked. The rest:

- 24 name no base model;
- 37 are not language models (image, audio, speech);
- 22 have a base model without a tokenizer.json;
- 13 have an architecture this llama.cpp cannot run;
- 10 are gated.

Only 13 of the 192 matched Python on every text (Hunyuan, Spark, Granite 4.2, DeepSeek V4 builds). Each
difference below was put down to a cause by testing it where possible. For example, a difference counts
as "normalizer not applied" only if Python with the normalizer removed gives llama.cpp's exact ids.

| Cause | GGUF repos | What happens |
|---|---|---|
| Normalizer not applied | 130 | Qwen 2 to 3.x ask for NFC; llama.cpp skips it, so a decomposed "é" (e + U+0301) tokenizes as two characters. Among the 42 texts only decomposed ones show it (macOS file names, some pasted text), and 92 repos differ in nothing else; ordinary Bengali, Punjabi, Odia, Hindi and Yoruba text shows it too (see [below](#does-llamacpps-missing-nfc-change-what-a-model-does)) |
| Special-looking text | 33 | In Qwen 2 and 3 (the `qwen2` pre-tokenizer), llama.cpp turns a literal `</s>` in the text into a control token when it parses special tokens, as llama-server does for prompts. The GGUF and Python both have it as an ordinary token |
| BOS | 26 | llama.cpp adds `<bos>` where tokenizer.json does not: 24 Gemma 4 repos (whose chat template writes `<bos>` itself), LFM2.5-Audio and a MiniCPM5; what that does to Gemma 4 is measured [below](#does-llamacpps-extra-bos-change-what-gemma-4-does) |
| Decode clean-up | 13 | GLM, LFM2.5, Granite 4.1, Nemotron: llama.cpp decodes `a !== null` as `a!== null`, the old `clean_up_tokenization_spaces`, which 12 of these 13 models turn off |
| Hindi and Thai | 10 | Qwen 3.5, gpt-oss, Llama 4, Nemotron: a virama or vowel sign lands in a different piece (स्त against स + ्त) |
| `\r\n` | 4 | Laguna: one token in Python, two in llama.cpp |
| BERT embeddings | 2 | nomic-embed-text-v1.5 and mxbai-embed-large: decode adds a leading space, a word over 100 characters is split instead of becoming `[UNK]`, and Korean and Hindi accents are stripped differently |

On everyday text, 46 differ, nearly all for three of those reasons: the extra BOS, the space clean-up and
Laguna's `\r\n`, plus the two BERT models. Beyond that, a umt5 text encoder differs in many places, but image
pipelines that load it do their own tokenizing. llama.cpp also aborts, rather than returning an error, when
asked to tokenize with a GGUF whose vocabulary type is `none` (an LFM2.5-Audio tokenizer file).

Rechecked in November 2026 with llama.cpp 1.0.0, against 0.7.0 on the same 300 repos (the Hub's ranking had
moved, so 175 could be checked in 0.7.0 and 184 in 1.0.0, which runs DeepSeek V4.1, LFM3 and flint). The
missing NFC (125 repos), the special-looking text (27) and Gemma 4's extra BOS (18) are unchanged. The space
clean-up is fixed in all but one repo (9 to 1), and so are gpt-oss's Hindi and Thai marks. 33 repos now match
Python on every text, against 13 in 0.7.0.

## Does a disagreement change what the model does?

A different id only matters if the model then does something different. `python -m tokcpu effect`
(`tokcpu/effect.py`) measures this for the most common difference above, final sigma, in three affected
models:

- all-MiniLM-L6-v2 and bge-small-en-v1.5, two of the embedding models most often run in the browser;
- bert-base-multilingual-uncased, an uncased BERT that was trained on Greek.

Each Greek text is tokenized by Python and by transformers.js 4.3.1. Both id sequences then go through the
same model, weights and PyTorch code, so the tokenizer is the only difference. The texts come from two
sources:

- [Belebele](https://huggingface.co/datasets/facebook/belebele): 900 Greek questions on 488 passages of
  edited prose, as written and in capitals, as in a headline, a sign or a search typed with caps lock;
- [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2): 5,000 Greek web pages, as found.

![Embedding drift and retrieval changes from the final-sigma difference](effect/figure.svg)

**How often.**

- In edited prose the ids almost never differ: 1 passage and 1 question in Belebele, both because of the
  acronym ΠΕΣ.
- On the web they differ often. 788 of the 5,000 pages (16%) have different ids somewhere, from headlines,
  menus and names in capitals. Within the text a model actually reads, 329 pages differ for
  all-MiniLM-L6-v2 (its first 256 tokens), 427 for bge (512 tokens) and 544 for mBERT (512 of its longer
  Greek tokens).
- Text in capitals differs almost every time: 671 of the 900 questions, and every passage.

**How much.** Over the questions and passages in capitals, the median drift (1 − cosine between the two
embeddings) is:

| Model | Median drift | 90th percentile |
|---|---|---|
| all-MiniLM-L6-v2 | 0.012 | 0.030 |
| bge-small-en-v1.5 | 0.004 | 0.014 |
| mBERT | 0.030 | 0.078 |

That is about the median gap between a question's first and second passage, or, for mBERT, ten times it.
So rankings move. The table below uses questions in capitals and passages as written, with the passages
embedded from Python's ids (an index built offline) and the questions from transformers.js's (a search box
in the browser):

| Model | Top passage changes | Top 10 changes | Gold passage first, Python | Gold passage first, transformers.js |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 12% of questions | 48% | 2.1% | 2.2% |
| bge-small-en-v1.5 | 18% | 61% | 9.0% | 9.4% |
| mBERT | 44% | 74% | 23.3% | 31.9% |

For questions as written, the ranking changes for exactly one question. Panel B of the figure shows when a
ranking changes: the more word-final Σ a question holds, the likelier its top passage changes. With one,
7% (English models) to 37% (mBERT) of questions get a different top passage. With four or more, it is
24% to 70%.

**Which side is right.** The two English models barely retrieve Greek at all, so for them the difference
reshuffles rankings without changing accuracy: the gold passage moves up about as often as down (353
against 270 questions for all-MiniLM-L6-v2, 276 against 296 for bge). mBERT
retrieves better with transformers.js's ids, and this is not an accident:

- JavaScript lowercases by Unicode's rule, as Python's own `str.lower()` does, so a word in capitals comes
  back with its ς. For 1,157 of the 1,159 Belebele texts in capitals whose ids differ, transformers.js gives
  exactly the ids of the same text as written. Python's tokenizer never does.
- The Rust library lowercases each character on its own, so an uncased model reading Python's ids sees σ
  where the language has ς.
- Google's original BERT tokenizer lowercases each word with `str.lower()`
  ([tokenization.py](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/tokenization.py#L213)).
  On Python 3 it gives transformers.js's ids for all 2,776 Belebele texts, for all three models. The older
  Python tokenizer in transformers v4 (`use_fast=False`) runs the same code but first lowercases the text
  one character at a time
  ([tokenization_utils.py](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/tokenization_utils.py#L652-L653)),
  so it gives the Rust library's ids for every text.
- As a result, Python's accuracy falls from 31.9% to 23.3% when the question is typed in capitals, while
  transformers.js's stays at 31.9%. In 416 questions the gold passage ranks higher with transformers.js's
  ids, and in 105 lower.

Here, the reference implementation is the one that hurts the model, and it is also the one that departs
from the code BERT was released with. Google's code also ran on Python 2, where lowercasing gives σ, so
the code alone cannot say which the models were trained on. tokenizers.js has since moved to the
reference's σ, in 0.3.0 ([tokenizers.js#56](https://github.com/huggingface/tokenizers.js/pull/56),
released 2026-12-22).

The experiment needs `pip install torch matplotlib pyarrow`. It takes about 15 minutes on a laptop CPU and
writes [`effect/summary.md`](effect/summary.md) and the figure. The paired dataset,
[`effect/pairs.jsonl.gz`](effect/pairs.jsonl.gz), is in the repository, so the experiment does not need
Node. Each row holds a text and, per model, Python's ids and transformers.js's ids where they differ, both
cut to the first 512. A web page is kept under its FineWeb-2 id rather than its text, and only if its ids
differ. Delete the file to build it again; that needs Node 22 and `cd fuzz && npm install`.

## Does llama.cpp's missing NFC change what a model does?

Yes: badly for text that arrives decomposed, and measurably for ordinary Bengali. `python -m tokcpu nfc`
(`tokcpu/nfc.py`) measures the largest llama.cpp difference above, the NFC normalizer it skips for Qwen 2
to 3.x, in Qwen2.5-1.5B-Instruct and Qwen3-1.7B. Each prompt is a Belebele multiple-choice question in the
model's chat template, tokenized by Python (`tokenizers`, from the model's tokenizer.json) and by
llama.cpp 0.7.0 (from the official GGUF's vocabulary). Both id sequences go through the same model,
weights and PyTorch code, so the tokenizer is the only difference; the model's answer is the most likely
of A to D. There are two settings:

- **As written.** NFC changes ordinary text in some languages: it splits letters such as Bengali য়
  (U+09DF, into য + ়), and composes or reorders marks. Over all of Belebele, the passages whose ids
  differ in llama.cpp (with Qwen2.5's vocabulary) are 474 of 488 in Assamese, 465 in Bengali, 449 in Punjabi, 345 in Yoruba, 268 in
  Odia, 137 in Hindi, 95 in Burmese, and about 30 in several Arabic varieties. None of the GGUF
  campaign's 42 texts held such letters.
- **Arriving decomposed (NFD)**, as macOS file names and some copied text do. Python composes it back;
  llama.cpp does not.

![Belebele accuracy with Python's ids and with llama.cpp's, by language, for two Qwen models](effect/nfc/figure.svg)

**Decomposed text breaks the models.** In NFD, Vietnamese and Korean take 2.7 to 2.9 times as many
tokens in llama.cpp. Korean falls to chance and Vietnamese most of the way there: Qwen2.5 drops from 71%
to 40% in Vietnamese and from 69% to 25% in Korean, Qwen3 from 64% to 34% and from 54% to 25%, and 46% to
68% of the answers change. In French and German, where only accented letters split, 6.5% to 19% of
answers change but accuracy does not move significantly.

**Ordinary text changes less.** In Bengali, every prompt differs and 23% of answers change in both
models. Qwen3's accuracy falls from 44.5% to 36.5%: 23 questions only Python's ids get right, against 7
only llama.cpp's (p = 0.005, exact McNemar test). Qwen2.5's falls from 46.5% to 44.0%, which is not
significant. In Punjabi, Odia, Hindi and Yoruba, 1% to 13.5% of answers change and accuracy does not move
significantly. These small models answer these languages only somewhat above chance (25%), which leaves
accuracy little room to fall.

**The model notices nearly every time.** In 3,049 of the 3,066 prompts whose ids differ, the model finds
llama.cpp's version more surprising (a higher negative log-likelihood); 16 of the 17 exceptions are
Yoruba. Bengali goes from 1.65 to 2.07 bits per character in Qwen2.5, and Korean in NFD from 1.9 to
5.4. The English control differs in no prompt.

Which side is right is clearer than for final sigma: the tokenizer.json, which defines the model's ids,
asks for NFC, and the surprise numbers say llama.cpp's ids are ones the model has rarely seen. Two
limits: llama.cpp users run quantized weights, while this uses the full-precision model to isolate the
tokenizer; and it covers two small models and the first 200 questions of each language.
[`effect/nfc/summary.md`](effect/nfc/summary.md) has every number, with token counts and p-values, and
`results.json` every question.

**The fix is one line.** Normalize text to NFC before llama.cpp tokenizes it: `unicodedata.normalize("NFC", text)`
in Python, `text.normalize("NFC")` in JavaScript. For all 4,000 prompts here, both models, every language,
as written and decomposed, llama.cpp then gives exactly Python's ids; the command checks this last.

The experiment needs `pip install torch matplotlib` and `brew install llama.cpp`. It downloads about 7 GB
of weights at pinned revisions and took 2 hours 45 minutes on an Apple M4's GPU. It saves after each
language, so an interrupted run picks up where it stopped.

## Does llama.cpp's extra BOS change what Gemma 4 does?

Yes, both ways. A second `<bos>` costs Gemma 4 six points of accuracy, while for text with no template,
llama.cpp's one `<bos>` nearly doubles it. `python -m tokcpu bos` (`tokcpu/bos.py`) measures the BOS
difference above in google/gemma-4-E2B-it. Gemma 4's tokenizer.json adds no `<bos>`, because its chat
template writes one; llama.cpp adds one anyway. The method is the NFC experiment's: the first 200 Belebele
questions in English, German, Hindi and Chinese, tokenized by Python and by llama.cpp, and both id
sequences through the same weights in PyTorch (bfloat16, since Gemma overflows float16). Both are scored on
the same tokens, so the extra `<bos>` is the only difference. There are two settings:

- **Chat template.** The prompt as the template renders it, `<bos>` included. Python's ids start with one
  `<bos>`, llama.cpp's with two.
- **Plain text.** The same question as a completion ending in "Answer:", with no template. Python's ids
  have no `<bos>`, llama.cpp's have one.

**Which llama-server endpoints send two.** Two `<bos>` reach the model only when the program renders the
template itself and hands llama.cpp the text. llama-server 0.7.0 (b11669) was asked the first English
question three ways:

- `/v1/chat/completions` renders the template itself, drops the template's `<bos>` and adds its own, so it
  sends one, the same 187 tokens as Python.
- `/completion` and `/v1/completions`, given the text the template renders in Python, send two (188) and
  log a warning about it.

The chat endpoint turns Gemma 4's thinking on by default; the counts above turn it off, as transformers'
template does.

| Setting | Accuracy, Python | Accuracy, llama.cpp | Only Python right | Only llama.cpp right | Answer changed | Bits per character, Python → llama.cpp |
|---|---|---|---|---|---|---|
| Chat template (one `<bos>` against two) | 71.0% | 65.0% | 59 | 11 | 11.2% | 1.886 → 1.817 |
| Plain text (none against one) | 35.5% | 66.8% | 72 | 322 | 65.2% | 3.597 → 1.767 |

The table covers all 800 questions in each setting.

**Two `<bos>` hurt.** Accuracy falls in all four languages: from 80.5% to 71.5% in English, 69.5% to 61.5%
in Chinese and 63.5% to 58.5% in Hindi (p = 0.0003, 0.0001 and 0.02, exact McNemar test). German's
70.5% to 68.5% is not significant. Over all 800 questions p = 4.5 × 10⁻⁹, and 11% of answers change.
Unlike NFC, surprise points the other way: llama.cpp's ids are *less* surprising in 794 of 800 prompts,
though only by about 4%. So here a lower negative log-likelihood on the prompt does not mean the model reads
it better.

**No `<bos>` hurts more.** Without a template, Python's ids carry no `<bos>`, and Gemma 4 does little better
than chance (25%): 35.5% against 66.8% with llama.cpp's `<bos>` (p = 7.7 × 10⁻³⁹). Bits per
character halve, and every one of the 800 prompts is less surprising with llama.cpp's ids. Here llama.cpp
is the right side: Gemma expects a `<bos>`. Python leaves it out only because the template is meant to
write it.

So neither tokenizer is right on its own. Gemma 4 wants exactly one `<bos>`. Text from the chat template
should reach llama.cpp without it (llama-server's chat endpoint strips it), or be tokenized with
`add_special=false`. Plain text sent through Python's tokenizer needs one added.

Two limits: one small model, four languages and 200 questions each; and full-precision weights, where
llama.cpp users run quantized ones. [`effect/bos/summary.md`](effect/bos/summary.md) has every number, and
`results.json` every question.

The experiment needs `pip install torch "transformers>=5"` (4.57 cannot load Gemma 4's tokenizer) and
`brew install llama.cpp`. It downloads about 13 GB (10 GB of weights, and the 2.8 GB GGUF for
llama-server), uses about 11 GB of memory and took 36 minutes, download included, on an Apple M4's GPU.
It saves after each language, so an interrupted run picks up where it stopped.

## Checking it

`python -m pytest tests` (about a minute; CI runs it on every push):

- every tick of every run is compared with the machine's own rules applied directly (`Machine.step`);
- every Brainfuck output is compared with a plain interpreter (`interpret` in `tokcpu/bf.py`), for each
  program on both rung 2 and rung 3;
- the files survive the library's own save and reload, and run through `transformers`' AutoTokenizer;
- with transformers.js installed (`cd tests && npm install`), the compiled Hello World runs tick for
  tick the same in JavaScript;
- the sorter and two heads on one tape are checked tick for tick against a direct reference step;
- the elementary automata are checked every tick against the block rules, and every generation against
  the same automaton computed directly (`evolve`): Rules 110, 30, 90, 184 and 1, Rule 110 on its ether,
  and 80 random rules, starts and backgrounds. With transformers.js installed, Rule 110 on its ether runs
  400 ticks the same in JavaScript;
- the page's own compiler (`web/tokcpu.js`) writes the same `tokenizer.json` as Python, byte for byte,
  for the busy beaver, 20 random machines and 30 automata.

Tested with `tokenizers` 0.22 and 0.23, `transformers` 4.57 and 5.20, and transformers.js 3.7.6 and 3.8.1, on
Python 3.13. CI also runs Python 3.10.

## Run it

```
pip install -r requirements.txt
python -m tokcpu build                                    # writes every tokenizer into tokenizers/
python -m tokcpu run tokenizers/brainfuck programs/hello.bf
python -m tokcpu run tokenizers/brainfuck programs/grid.bf --auto      # through AutoTokenizer
python -m tokcpu run tokenizers/brainfuck programs/reverse.bf --input stressed
python -m tokcpu run tokenizers/4-state-busy-beaver --show 1           # print every tick
python -m tokcpu run tokenizers/increment --show 1        # the page's guided example: 1011 becomes 1100
python -m tokcpu run tokenizers/hello                     # the compiled one; start.txt holds its tape
python -m tokcpu run tokenizers/sort --show 2             # the block automaton, sorting a pangram
python -m tokcpu ca tokenizers/rule110 --gens 24          # Rule 110, one row a generation
python -m tokcpu ca tokenizers/rule110-ether --gens 300 --shade --png rule110.png
```

Each folder in `tokenizers/` holds `tokenizer.json` and `tokenizer_config.json`, so it loads with
`AutoTokenizer.from_pretrained` and can go on the Hugging Face Hub like any other tokenizer. The build
is deterministic and takes under a second, so git keeps only the small machines' files.

`python -m tokcpu hub your-name/tokcpu` stages all of them as one Hub repo in `build/hub`: the universal
tokenizer at the root, with Hello World's tape as `start.txt`, and the others in subfolders. `--push`
uploads it.

`python -m tokcpu release v1.0 --hub-revision SHA` writes the frozen release into `build/release/`: the
incrementer and the universal tokenizer with their tapes, the expected final tapes (from the machines'
own rules, not from a tokenizer library), `repro/run.py`, the final-sigma reproduction, a snapshot of
the 2026-10-19 compatibility results, `SHA256SUMS`, and a zip of it all.

## Files

```
tokcpu/machine.py     the machine model: one head on a string tape, two-character windows, rules
tokcpu/compile.py     machine -> tokenizer.json (BPE merges, added tokens, the tag-deleting decoder)
tokcpu/small.py       rung 1: a binary counter, the 4-state busy beaver, binary increment (the page's guided step), any table
tokcpu/bf.py          rungs 2 and 3: the Brainfuck compiler, the universal interpreter, a reference interpreter
tokcpu/blocks.py      parallel ticks: a block cellular automaton, and the sorter
tokcpu/elementary.py  the 256 elementary cellular automata, Rule 110 among them, as block automata
tokcpu/fuzz.py        differential fuzzing of tokenizer runtimes, with the machine as oracle
tokcpu/compat.py      the same runtimes against Python on real Hub tokenizers, and the report
tokcpu/gguf.py        llama.cpp against Python on Hub GGUFs, from their headers alone
tokcpu/effect.py      does final sigma change embeddings and retrieval? (figure.py draws it)
effect/               its paired dataset, summary and figure
tokcpu/nfc.py         does llama.cpp's missing NFC change Qwen's answers? Results in effect/nfc/
tokcpu/bos.py         does llama.cpp's extra <bos> change Gemma 4's answers? Results in effect/bos/
.github/workflows/    the tests on every push; compat.yml, the top 1,000 again on each new release; pages.yml,
                      web/ and the dashboard on GitHub Pages
fuzz/                 the JavaScript runtimes for the fuzzer (runtimes.mjs) and compat (compat.mjs), pinned;
                      llama_tok.c, llama.cpp's tokenizer for gguf
fuzz/swift/           the swift-transformers bridge for check and compat (a Swift package, pinned)
notes/                swift-transformers.md: where it differs from Python, by cause, with a repro for each
tokcpu/__main__.py    build, run, and stage the Hub repo
tokcpu/release.py     the frozen release bundle
repro/                run.py, the release's minimal runner; sigma.py and sigma.mjs, the small final-sigma reproduction
tokcpu/hub_card.md    the Hub repo's model card
programs/             hello, alphabet, grid, jumps, and reverse (reads input)
tests/                the checks above, and the transformers.js runner
web/                  the interactive page; `build` copies its tokenizers into web/tok/; incrementer.gif, its guide recorded
web/compat/           the dashboard, reading the tables `report --tables` writes into web/compat/data/
web/tokcpu.js         the page's compiler: a Turing machine table or an elementary automaton -> tokenizer.json
```

## License

MIT, see [LICENSE](LICENSE).
