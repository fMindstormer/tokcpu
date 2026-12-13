# swift-transformers against Python

swift-transformers (huggingface/swift-transformers) is the Swift re-implementation of tokenizer.json whose
`Tokenizers` module MLX Swift uses. This note lists where it gives other ids or text than Python, by cause
and model, with one minimal repro for each.

## What was run

- **swift-transformers 1.4.0** (the latest release, tagged 2026-11-02), pinned in `fuzz/swift/Package.swift`, with
  every package it pulls in pinned in `fuzz/swift/Package.resolved`. Built with Swift 6.4.2 (Command Line
  Tools) and run on macOS 27.2.1. swift-transformers does its regexes and much of its Unicode work in
  Foundation, which comes with the OS, so another macOS (or Linux) could answer differently.
- **Loaded as `AutoTokenizer.from(modelFolder:)` loads a folder.** That is the call MLX Swift's tokenizer
  loader makes. The only change: `clean_up_tokenization_spaces` is off, because the Python side decodes with
  `clean_up_tokenization_spaces=False` and swift-transformers takes that setting only from
  tokenizer_config.json. `AutoTokenizer.from(pretrained:)` differs in one way: it also picks a class by
  name. One difference comes from that (Mistral, below). The bridge's `--pretrained` flag loads that way.
- **Python references:** `tokenizers` 0.23.3 and `transformers` 5.27.1, the versions of the last CI run.
- **Texts:** the 42 texts of `python -m tokcpu check`. Encode adds special tokens; decode skips them.
- **JavaScript columns:** not run on this branch. The user declined `npm ci` and Node 22 for it, and the
  only Node here is 24, which has V8's JSON.parse bug. They come from the published compat run of
  2026-12-11 instead (`compat-results` branch: Node 22.23.5, transformers.js 3.8.1 and 4.3.2,
  @huggingface/tokenizers 0.2.0, against the same `tokenizers` and `transformers` versions). Where the JS
  runtimes are installed, `--runtimes js,swift` shows all four side by side.

Build, then check:

    swift build -c release --package-path fuzz/swift
    python -m tokcpu check --runtimes swift google-bert/bert-base-uncased        # or --runtimes js,swift

The first build downloads about 65 MB of Swift packages (git clones of swift-transformers, swift-jinja,
swift-huggingface, swift-crypto, swift-asn1, swift-collections, yyjson and EventSource) and takes about
7 CPU-minutes.

## Results

### Seven models

Texts, of 42, where each runtime differs from both Python references (the JavaScript columns are the
published 2026-12-11 run's):

| Model | Kind | swift-transformers 1.4.0 | transformers.js 3.8.1 | transformers.js 4.3.2 | tokenizers.js 0.2.0 |
|---|---|---|---|---|---|
| google-bert/bert-base-uncased | WordPiece | 7 | 1 | 1 | 1 |
| sentence-transformers/all-MiniLM-L6-v2 | WordPiece | 7 | 1 | 1 | 1 |
| Qwen/Qwen2.5-0.5B-Instruct | ByteLevel BPE | 0 | 0 | 0 | 0 |
| unsloth/Llama-3.2-1B-Instruct | ByteLevel BPE | 0 | 0 \* | 0 \* | 0 \* |
| google-t5/t5-small | Unigram | 0 | 1 | 1 | 1 |
| mistralai/Mistral-7B-Instruct-v0.3 | Metaspace BPE | 2 | 0 | 0 | 0 |
| openai/clip-vit-base-patch32 | ByteLevel BPE | cannot load | 4 | 3 | 3 |

\* unsloth/Llama-3.2-1B-Instruct is not in the top 1,000. Its tokenizer.json is byte for byte the one the
published run checked for casperhansen/llama-3.3-70b-instruct-awq.

They differ in different places. The JavaScript runtimes' differences on these models are the final sigma
(BERT, MiniLM, CLIP) and U+FEFF and U+0085 (T5, CLIP). swift-transformers agrees with Python on those
texts in every model it loads. It differs instead on control and format characters and a Hindi decode
(BERT, MiniLM) and on runs of spaces (Mistral), and cannot load CLIP. Byte-level BPE (Qwen, Llama) and
T5's Unigram agree with Python on every text.

### The top 100

`python -m tokcpu compat --top 100 --runtimes swift`, run on 2026-12-12: 53 of the 100 most-downloaded
models have a tokenizer.json, in 38 distinct files. The JavaScript rows are the published run's results
for the same 53 models (matched by tokenizer.json hash).

| Runtime | Same | Differs | Cannot load | Same, by downloads |
|---|---|---|---|---|
| swift-transformers 1.4.0 | 34 | 10 | 9 | 42.0% |
| transformers.js 3.8.1 | 30 | 23 | 0 | 38.0% |
| transformers.js 4.3.2 | 30 | 23 | 0 | 38.0% |
| tokenizers.js 0.2.0 | 30 | 23 | 0 | 38.0% |

One of the nine that cannot load, FacebookAI/roberta-base, comes from how `compat` works. It checks each
distinct tokenizer.json once, with the first repo's tokenizer_config.json. roberta-base shares its
tokenizer.json with microsoft/Florence-2-base, whose config names `Florence2Tokenizer`.
swift-transformers picks its class from that file. With its own config, roberta-base agrees with Python on
every text, which makes it 35 same and 8 cannot load (42.9% of downloads same, 43.7% differ, 13.3% cannot
load).

- **Differs (10 models):** every BERT-style WordPiece model in the top 100, all on the same 7 texts:
  sentence-transformers/all-MiniLM-L6-v2 and Xenova/all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L6-v2,
  BAAI/bge-small-en-v1.5, BAAI/bge-base-en-v1.5, BAAI/bge-large-en-v1.5, nomic-ai/nomic-embed-text-v1.5,
  google-bert/bert-base-uncased, distilbert/distilbert-base-uncased, facebook/contriever. Six of the
  seven texts come from one cause and the seventh from another (below). The JavaScript runtimes differ on
  these models only in `greek`.
- **Cannot load (9 models):** listed under the cause below. The JavaScript runtimes load all of them.
- **Same (34 models):** every byte-level BPE model it loads (the Qwen 2.5, 3, 3.5 and 3.8 families,
  GPT-2, gpt-oss, Whisper, DeepSeek-V3.2, GLM, granite, CLAP and more), Gemma 4, and every SentencePiece
  Unigram model it loads (T5, XLM-R, multilingual-e5, gte-multilingual, bge-m3, bge-reranker-v2-m3,
  snowflake-arctic-embed). On the Unigram models with WhitespaceSplit, the JavaScript runtimes differ in
  `next-line` and swift-transformers does not. On bge-m3, bge-reranker-v2-m3, multilingual-e5-small, snowflake-arctic-embed-l-v2.0 and
  dolphin-2.9.1-yi-1.5-34b, the two Python references disagree with each other on some texts.
  swift-transformers sides with `tokenizers` there, as the JavaScript runtimes do.

## Differences by cause

Source references are to swift-transformers 1.4.0. Each repro below gives the Python ids from `tokenizers`;
`transformers` gives the same ones. To run the Swift side, start the bridge and give it a folder with the
model's tokenizer files:

    printf '%s\n' '{"op":"load","dir":"/path/to/bert-base-uncased"}' '{"op":"encode","texts":["bell\u0007"]}' \
        | fuzz/swift/.build/release/compat

### clean_text keeps controls (every BERT-style WordPiece model)

`BertNormalizer`'s clean_text should delete NUL, U+FFFD and every control, format, private-use or
unassigned character (except tab, newline and carriage return, which become spaces). swift-transformers
keeps them all. Its guard returns the character in the branch meant to drop it
(`Normalizer.swift:201`, `else { return "\(c)" }`). It also looks only at the first scalar of each
Character, and turns only `\t`, `\n` and `\r` into a space.

What happens next depends on the character. The word that holds it becomes `[UNK]`. Or the word is split
there: BertTokenizer's own basic tokenizer splits on `CharacterSet.whitespaces`, which on this macOS
contains U+200B (`BertTokenizer.swift:264`), and ICU's `\s` in the BertPreTokenizer regex matches U+0085.
Python joins the two halves into one word instead.

- The 10 WordPiece models above: `controls` (BEL, NUL, ESC, DEL), `zero-width` (U+200B, U+200C, U+200D,
  U+2060), `byte-order-mark` and `byte-order-mark-inside` (U+FEFF), `next-line` (U+0085), `private-use`
  (U+E000, U+F0000).
- Repro (bert-base-uncased): `"bell\x07"` → Python `[101, 4330, 102]` (`bell`); Swift `[101, 100, 102]`
  (`[UNK]`). And `"a\u200bb"` → Python `[101, 11113, 102]` (`ab`); Swift `[101, 1037, 1038, 102]`
  (`a`, `b`).
- The JavaScript runtimes do not have this one. They differ on these models only in `greek` (the final
  sigma), where swift-transformers agrees with Python: its `lowercased()` maps one scalar at a time.

### `##` kept before a mark (the WordPiece decoder)

The WordPiece decoder strips the `##` from a continuation token with `token.hasPrefix("##")`
(`Decoder.swift:92`). Swift compares Characters there, and a `#` followed by a combining or spacing mark is
a single Character. So when a continuation token starts with a mark (Hindi vowel signs, for example),
`"##ि"` does not start with `"##"`. The token keeps its `##` and gets a space in front, as if it began a
word.

- The 10 WordPiece models above: `hindi`, in decode. `नमसत दनिया!` comes back as `नमसत दन ##िय ##ा!`.
- Repro (bert-base-uncased): decode `[1339, 29877]` (`ह`, `##ि`) → Python `"हि"`; Swift `"ह ##ि"`.

### Metaspace split ignored (Mistral's tokenizer, and any with `"split": false`)

A Metaspace pre-tokenizer with `"split": false` leaves the text in one piece, so BPE can merge across a
`▁`: runs of spaces become `▁▁`, `▁▁▁`. swift-transformers ignores `split` and always cuts before every
`▁` (`PreTokenizer.swift:259`), so a run of spaces stays one `▁` per space.

- mistralai/Mistral-7B-Instruct-v0.3: `code` (indentation) and `whitespace`. (Not in the top 100.)
- Repro: `"a   b"` (three spaces) → Python `[1, 1032, 1027, 1055]` (`<s> ▁a ▁▁ ▁b`); Swift
  `[1, 1032, 29473, 29473, 1055]` (`<s> ▁a ▁ ▁ ▁b`).
- Loaded with `AutoTokenizer.from(pretrained:)` instead of `from(modelFolder:)`, Mistral also differs on
  `single-space`. tokenizer_config.json names `LlamaTokenizer` with `legacy: false`, so
  `LlamaPreTrainedTokenizer` puts a `▁` in front of the text itself (`Tokenizer.swift:1040`), and a text
  that is one space becomes two `▁`: `" "` → Python `[1, 29473]` (`<s> ▁`); Swift `[1, 29473, 29473]`
  (`<s> ▁ ▁`).

### Cannot load: the tokenizer class

swift-transformers picks its model by the class named in tokenizer_config.json, not by tokenizer.json's
`model.type`. When the config names no class, it guesses `<model_type>Tokenizer` from config.json
(`Hub.swift:189`). It refuses a class it does not know (`Tokenizer.swift:202`). Three ways that fails:

- **A class it does not know:** openai/clip-vit-base-patch32 and laion/CLIP-ViT-B-32-laion2B-s34B-b79K
  (no class named; the guess is `ClipTokenizer`), openai/clip-vit-large-patch14 (`CLIPTokenizer`),
  sentence-transformers/all-mpnet-base-v2 (`MPNetTokenizer`), microsoft/Florence-2-base
  (`Florence2Tokenizer`). The error names the class: `The tokenizer type 'ClipTokenizer' is not
  supported.`
- **No class at all:** Systran/faster-whisper-small and ResembleAI/chatterbox have no
  tokenizer_config.json and no `model_type` to guess from: `The tokenizer class is not specified in the
  configuration.`
- **A class for another model:** sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 names
  `PreTrainedTokenizerFast`, which swift-transformers maps to its BPE model, but its tokenizer.json is
  Unigram. Building a BPE model without merges traps while loading (`BPETokenizer.swift:185`,
  `fatalError("BPETokenizer requires merges")`). That takes the whole process down, which `compat.py`
  handles by restarting the bridge.
- Repro: load openai/clip-vit-base-patch32's tokenizer.json, tokenizer_config.json and config.json (where
  the class is guessed from) with `AutoTokenizer.from(modelFolder:)`. It throws
  `TokenizerError.unsupportedTokenizer("ClipTokenizer")`, where Python and the JavaScript runtimes load
  it. tests/test_tokcpu.py builds both a refused class and the trap from a tokenizer of a
  few words.

### No decoder: tokens joined without spaces (a made-up tokenizer only)

When tokenizer.json has no decoder, `tokenizers` joins the tokens with spaces; swift-transformers joins them
with nothing (`Tokenizer.swift:688`). The one tokenizer in the top 100 without a decoder, chatterbox's,
cannot be loaded in swift-transformers, so this shows only on a made-up tokenizer.

- Repro: a WordLevel tokenizer with vocabulary `[UNK]`, `the`, `dog`, a Whitespace pre-tokenizer, no
  decoder, and `tokenizer_class` `BertTokenizer`. Decode `[1, 2]` → Python `"the dog"`; Swift `"thedog"`.

## Notes on the bridge

- swift-transformers does not throw from encode or decode: where it fails, it traps and the process dies.
  `compat.py` then starts it again, loads the tokenizer again, and asks again one item at a time. Only the
  items that kill it are lost, each reported as `crashed: <the fatal error>`, with the cause `crashes on
  encode` or `crashes on decode`. No model here crashed in encode or decode, only in loading.
- Foundation's `JSONSerialization` drops a U+FEFF that starts a string while parsing, so the bridge reads
  requests with `JSONDecoder` instead. With `JSONSerialization`, every model seemed to lose the U+FEFF in
  `byte-order-mark`, which swift-transformers itself keeps.
- Results files name the runtime `swift-transformers@1.4.0`, its dashboard column is `swift_transformers`,
  and `versions.swift_os` records the macOS version.
