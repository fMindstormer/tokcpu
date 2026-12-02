# Tokenizer compatibility, 2026-12-02

`transformers` 5.25.0 and `tokenizers` 0.23.3 in Python against `transformers.js@3.8.1`, `transformers.js@4.3.2`, `@huggingface/tokenizers@0.2.0` on Node v22.23.5. Of the top 1000 models, 443 have a tokenizer.json (203 distinct files); 443 were checked on 42 texts.

| Runtime | Same | Differs | Cannot load | Same, by downloads |
|---|---|---|---|---|
| transformers.js@3.8.1 | 323 | 119 | 1 | 51.2% |
| transformers.js@4.3.2 | 328 | 114 | 1 | 51.4% |
| @huggingface/tokenizers@0.2.0 | 328 | 114 | 1 | 51.4% |

Models affected, by cause:

| Cause | tj3 | tj4 | tokenizers_js |
|---|---|---|---|
| byte fallback ignored | 5 | 5 | 5 |
| cannot load | 1 | 1 | 1 |
| final sigma (toLowerCase) | 71 | 71 | 71 |
| other | 14 | 9 | 9 |
| throws on decode of no ids | 3 | 3 | 3 |
| whitespace (U+FEFF, U+0085) | 44 | 41 | 41 |

## Since 2026-11-29

Changed: `transformers` 5.24.1 → 5.25.0. 440 models were checked both times.

**transformers.js@3.8.1**: no change.

**transformers.js@4.3.2**: no change.

**@huggingface/tokenizers@0.2.0**: no change.
