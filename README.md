# Tokenizer compatibility, 2026-12-07

`transformers` 5.27.0 and `tokenizers` 0.23.3 in Python against `transformers.js@3.8.1`, `transformers.js@4.3.2`, `@huggingface/tokenizers@0.2.0` on Node v22.23.5. Of the top 1000 models, 426 have a tokenizer.json (193 distinct files); 426 were checked on 42 texts.

| Runtime | Same | Differs | Cannot load | Same, by downloads |
|---|---|---|---|---|
| transformers.js@3.8.1 | 309 | 116 | 1 | 51.0% |
| transformers.js@4.3.2 | 313 | 112 | 1 | 51.1% |
| @huggingface/tokenizers@0.2.0 | 313 | 112 | 1 | 51.1% |

Models affected, by cause:

| Cause | tj3 | tj4 | tokenizers_js |
|---|---|---|---|
| byte fallback ignored | 5 | 5 | 5 |
| cannot load | 1 | 1 | 1 |
| final sigma (toLowerCase) | 69 | 69 | 69 |
| other | 13 | 9 | 9 |
| throws on decode of no ids | 3 | 3 | 3 |
| whitespace (U+FEFF, U+0085) | 44 | 41 | 41 |

## Since 2026-12-04

Changed: `transformers` 5.26.0 → 5.27.0. 417 models were checked both times.

**transformers.js@3.8.1**: no change.

**transformers.js@4.3.2**: no change.

**@huggingface/tokenizers@0.2.0**: no change.
