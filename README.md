# Tokenizer compatibility, 2026-11-29

`transformers` 5.24.1 and `tokenizers` 0.23.3 in Python against `transformers.js@3.8.1`, `transformers.js@4.3.2`, `@huggingface/tokenizers@0.2.0` on Node v22.23.5. Of the top 1000 models, 444 have a tokenizer.json (202 distinct files); 444 were checked on 42 texts.

| Runtime | Same | Differs | Cannot load | Same, by downloads |
|---|---|---|---|---|
| transformers.js@3.8.1 | 323 | 120 | 1 | 51.0% |
| transformers.js@4.3.2 | 328 | 115 | 1 | 51.3% |
| @huggingface/tokenizers@0.2.0 | 328 | 115 | 1 | 51.3% |

Models affected, by cause:

| Cause | tj3 | tj4 | tokenizers_js |
|---|---|---|---|
| byte fallback ignored | 5 | 5 | 5 |
| cannot load | 1 | 1 | 1 |
| final sigma (toLowerCase) | 73 | 73 | 73 |
| other | 13 | 8 | 8 |
| throws on decode of no ids | 3 | 3 | 3 |
| whitespace (U+FEFF, U+0085) | 44 | 41 | 41 |

## Since 2026-11-25

The same versions as before. 238 models were checked both times.

**transformers.js@3.8.1**: no change.

**transformers.js@4.3.2**: no change.

**@huggingface/tokenizers@0.2.0**: no change.
