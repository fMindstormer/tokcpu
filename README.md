# Tokenizer compatibility, 2026-12-11

`transformers` 5.27.1 and `tokenizers` 0.23.3 in Python against `transformers.js@3.8.1`, `transformers.js@4.3.2`, `@huggingface/tokenizers@0.2.0` on Node v22.23.5. Of the top 1000 models, 420 have a tokenizer.json (193 distinct files); 420 were checked on 42 texts.

| Runtime | Same | Differs | Cannot load | Same, by downloads |
|---|---|---|---|---|
| transformers.js@3.8.1 | 304 | 115 | 1 | 50.6% |
| transformers.js@4.3.2 | 307 | 112 | 1 | 50.7% |
| @huggingface/tokenizers@0.2.0 | 307 | 112 | 1 | 50.7% |

Models affected, by cause:

| Cause | tj3 | tj4 | tokenizers_js |
|---|---|---|---|
| byte fallback ignored | 5 | 5 | 5 |
| cannot load | 1 | 1 | 1 |
| final sigma (toLowerCase) | 68 | 68 | 68 |
| other | 12 | 9 | 9 |
| throws on decode of no ids | 3 | 3 | 3 |
| whitespace (U+FEFF, U+0085) | 46 | 43 | 43 |

## Since 2026-12-07

Changed: `transformers` 5.27.0 → 5.27.1. 409 models were checked both times.

**transformers.js@3.8.1**: no change.

**transformers.js@4.3.2**: no change.

**@huggingface/tokenizers@0.2.0**: no change.
