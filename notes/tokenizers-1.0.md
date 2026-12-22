# tokenizers 1.0 against 0.x

tokenizers 1.0.0 (2026-12-15) is a new engine under a new Python API: `Tokenizer` is an editable description,
and `.compile()` gives the object that encodes and decodes. `transformers` 5.27.1 still requires
`tokenizers<0.24`, so 0.23.3 stays the reference here and 1.x runs beside it, in an environment of its own:

    python3 -m venv fuzz/tokenizers1/.venv && fuzz/tokenizers1/.venv/bin/pip install -r fuzz/tokenizers1/requirements.txt
    python -m tokcpu check --runtimes tokenizers1 google-bert/bert-base-uncased
    python -m tokcpu fuzz          # includes 1.x once that environment exists

It needs Python 3.11 or later. `python -m tokcpu run` and `ca` work with either version installed.

## Hugging Face publishes the Hub comparison

https://huggingface.co/spaces/sbrandeis/tokenizers-v1-compat compares 1.0.0 with 0.23.3 on every distinct
tokenizer.json among the 10,000 most downloaded models: 1,066 files, from 3,554 models. Read on 2026-12-21:

- With 1.0.0, 17 tokenizers give other ids or text, and some do not load; each is under 1% of downloads.
- On `main`, 15 give other ids or text. It names the 12 most downloaded: 11 first differ in decoding, one in
  encoding. 4 files do not load: they have a `Split` or `Metaspace` after a `ByteLevel` pre-tokenizer, or
  another combination with it that 1.x does not support.

`python -m tokcpu compat --runtimes tokenizers1` has not been run on the Hub's models.

## What was run here

On macOS, 1.0.0 against 0.22.2, the version installed there. 0.23.3 was not run.

- **The machine:** 11 programs and automata went through the same tapes to the same end, Hello World's 154,137
  ticks among them.
- **The fuzzer:** 400 random machines (seed 1; 4,352 runs, 165,690 ticks) on each version, and 140 more through
  the bridge (seeds 11 and 12). No disagreements.
- **78,341 characters**, one at a time, through 34 normalizers and pre-tokenizers; and the characters that each
  of 64 regexes matches.
- **77 trained tokenizers** of the kinds the Hub uses (WordPiece, ByteLevel BPE with eight models' regexes,
  Metaspace, Llama 2 and Gemma styles, Unigram, WordLevel, and random added tokens), on 896 texts each. 56 gave
  the same ids and text on all of them. The other 21 are the added-token rows below and the doubled `<unk>`.

## What differs

| Cause | 0.x | 1.0.0 | Upstream |
|---|---|---|---|
| Added token matched in normalized text (what `add_tokens` does by default), under a normalizer that changes it | keeps its text | `token_to_id` gives `None`, `id_to_token` and `decode` give the normalized text; `get_vocab` is right | [#2773](https://github.com/huggingface/tokenizers/pull/2773) fixed `get_vocab`; [#2723](https://github.com/huggingface/tokenizers/pull/2723), closed, mentions `token_to_id`; no open issue found |
| `<unk>` listed twice in the vocabulary, one of them special (CamemBERT) | skipped when decoding | stays in the text | [#2731](https://github.com/huggingface/tokenizers/issues/2731), open |
| Non-ASCII added token under a ByteLevel decoder | decodes to U+FFFD | decodes to its text | [#2833](https://github.com/huggingface/tokenizers/issues/2833), intended |
| Whitespace added token with `rstrip`, repeated | one id each | one id for the run | no report found |
| `single_word` added token whose first match is rejected | an overlapping later match is missed | it is found | no report found |
| Characters newer than 0.x's Unicode tables | unassigned | normalized, split and lowercased | [#2728](https://github.com/huggingface/tokenizers/issues/2728), [#2729](https://github.com/huggingface/tokenizers/issues/2729), [#2730](https://github.com/huggingface/tokenizers/issues/2730), open |
| POSIX classes in a regex, such as `[[:punct:]]` | all of Unicode | ASCII only | known ([#2838](https://github.com/huggingface/tokenizers/pull/2838)); no Hub regex they checked has one |
| `\X` in a regex | a grapheme | does not load | no report found |

The two rows about how added tokens match hold for 0.23.3 by its source: `find_matches` in
`added_vocabulary.rs` does what 0.22.2's does.

## Repros

Run with either version installed:

```python
import json
from tokenizers import Tokenizer

def load(vocab, added, normalizer=None, pre=None, kind="BPE", **model):
    t = Tokenizer.from_str(json.dumps({"version": "1.0", "truncation": None, "padding": None, "normalizer": normalizer,
        "pre_tokenizer": pre, "post_processor": None, "decoder": None,
        "added_tokens": [{"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False, **a} for a in added],
        "model": {"type": kind, "vocab": vocab, **({"merges": []} if kind == "BPE" else {}), **model}}))
    return t.compile() if hasattr(t, "compile") else t

t = load({"[UNK]": 0, "a": 1}, [{"id": 2, "content": "Hello", "normalized": True}], {"type": "Lowercase"},
         {"type": "Whitespace"}, "WordLevel", unk_token="[UNK]")
print(t.encode("a Hello").ids, t.token_to_id("Hello"), t.id_to_token(2), t.decode([1, 2]))

t = load([["<unk>", 0.0], ["a", -1.0], ["<unk>", -2.0]], [{"id": 0, "content": "<unk>", "special": True}], kind="Unigram", unk_id=0)
print(repr(t.decode(t.encode("aβ").ids)))

chars = {"b": 0, "-": 1, "\n": 2}
print(load(chars, [{"id": 3, "content": "\n", "rstrip": True}]).encode("b\n\n\nb").ids)
print(load(chars, [{"id": 3, "content": "--", "single_word": True}]).encode("b---").ids)

punct = {"type": "Split", "pattern": {"Regex": "[[:punct:]]"}, "behavior": "Removed", "invert": False}
print(load({"!": 0, "€": 1}, [], pre=punct).encode("!€").ids)
```

| 0.22.2 | 1.0.0 |
|---|---|
| `[1, 2] 2 Hello a Hello` | `[1, 2] None hello a hello` |
| `'a'` | `'a <unk>'` |
| `[0, 2, 2, 2, 0]` | `[0, 2, 0]` |
| `[0, 1, 1, 1]` | `[0, 1, 3]` |
| `[]` | `[1]` |
