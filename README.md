# Tokenizer compatibility, 2026-12-22

`transformers` 5.27.1 and `tokenizers` 0.23.3 in Python against `transformers.js@3.8.1`, `transformers.js@4.3.2`, `@huggingface/tokenizers@0.3.0` on Node v22.24.0. Of the top 1000 models, 375 have a tokenizer.json (178 distinct files); 375 were checked on 42 texts.

| Runtime | Same | Differs | Cannot load | Same, by downloads |
|---|---|---|---|---|
| transformers.js@3.8.1 | 269 | 105 | 1 | 49.0% |
| transformers.js@4.3.2 | 272 | 102 | 1 | 49.2% |
| @huggingface/tokenizers@0.3.0 | 368 | 6 | 1 | 99.1% |

Models affected, by cause:

| Cause | tj3 | tj4 | tokenizers_js |
|---|---|---|---|
| byte fallback ignored | 3 | 3 | 0 |
| cannot load | 1 | 1 | 1 |
| final sigma (toLowerCase) | 62 | 62 | 0 |
| other | 11 | 8 | 3 |
| throws on decode of no ids | 3 | 3 | 3 |
| whitespace (U+FEFF, U+0085) | 44 | 42 | 0 |

## Since 2026-12-11

Changed: `node` v22.23.5 → v22.24.0; `@huggingface/tokenizers@0.2.0` → `@huggingface/tokenizers@0.3.0`. 365 models were checked both times.

**transformers.js@3.8.1**: no change.

**transformers.js@4.3.2**: no change.

**@huggingface/tokenizers@0.3.0**: 96 now match; 5 differ for other reasons.

96 now match:

- sentence-transformers/all-MiniLM-L6-v2 (was: final sigma (toLowerCase))
- cross-encoder/ms-marco-MiniLM-L6-v2 (was: final sigma (toLowerCase))
- BAAI/bge-small-en-v1.5 (was: final sigma (toLowerCase))
- google-bert/bert-base-uncased (was: final sigma (toLowerCase))
- sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (was: whitespace (U+FEFF, U+0085))
- Alibaba-NLP/gte-multilingual-base (was: whitespace (U+FEFF, U+0085))
- BAAI/bge-large-en-v1.5 (was: final sigma (toLowerCase))
- google-t5/t5-small (was: whitespace (U+FEFF, U+0085))
- sentence-transformers/all-mpnet-base-v2 (was: final sigma (toLowerCase))
- openai/clip-vit-base-patch32 (was: final sigma (toLowerCase); whitespace (U+FEFF, U+0085))
- sentence-transformers/paraphrase-multilingual-mpnet-base-v2 (was: whitespace (U+FEFF, U+0085))
- FacebookAI/xlm-roberta-base (was: whitespace (U+FEFF, U+0085))
- nomic-ai/nomic-embed-text-v1.5 (was: final sigma (toLowerCase))
- facebook/contriever (was: final sigma (toLowerCase))
- BAAI/bge-base-en-v1.5 (was: final sigma (toLowerCase))
- and 81 more

5 differ for other reasons:

- ResembleAI/chatterbox (throws on decode of no ids; whitespace (U+FEFF, U+0085) → throws on decode of no ids)
- almanach/camembert-base (whitespace (U+FEFF, U+0085) → other)
- nvidia/nemotron-3.5-asr-streaming-0.6b (other; throws on decode of no ids → throws on decode of no ids)
- nvidia/parakeet-tdt-0.6b-v3 (other; throws on decode of no ids → throws on decode of no ids)
- mixedbread-ai/deepset-mxbai-embed-de-large-v1 (other; whitespace (U+FEFF, U+0085) → other)
