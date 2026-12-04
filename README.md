# Tokenizer compatibility, 2026-12-04

`transformers` 5.26.0 and `tokenizers` 0.23.3 in Python against `transformers.js@3.8.1`, `transformers.js@4.3.2`, `@huggingface/tokenizers@0.2.0` on Node v22.23.5. Of the top 1000 models, 438 have a tokenizer.json (200 distinct files); 438 were checked on 42 texts.

| Runtime | Same | Differs | Cannot load | Same, by downloads |
|---|---|---|---|---|
| transformers.js@3.8.1 | 320 | 117 | 1 | 51.2% |
| transformers.js@4.3.2 | 324 | 113 | 1 | 51.4% |
| @huggingface/tokenizers@0.2.0 | 324 | 113 | 1 | 51.4% |

Models affected, by cause:

| Cause | tj3 | tj4 | tokenizers_js |
|---|---|---|---|
| byte fallback ignored | 5 | 5 | 5 |
| cannot load | 1 | 1 | 1 |
| final sigma (toLowerCase) | 70 | 70 | 70 |
| other | 13 | 9 | 9 |
| throws on decode of no ids | 3 | 3 | 3 |
| whitespace (U+FEFF, U+0085) | 44 | 41 | 41 |

## Since 2026-12-03

Changed: `transformers` 5.25.1 → 5.26.0. 435 models were checked both times.

**transformers.js@3.8.1**: no change.

**transformers.js@4.3.2**: no change.

**@huggingface/tokenizers@0.2.0**: no change.
