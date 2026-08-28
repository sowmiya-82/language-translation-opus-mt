# Translation Gateway

A general-purpose, self-hosted translation API. Send text, get the translation back
together with the time it took. Built on **FastAPI**, **CTranslate2** and quantized
**OPUS-MT** models.

The service is language-agnostic: it serves whatever models you install, detects the
source language automatically, and can reach pairs it has no direct model for by
pivoting through a shared language.

---

## Architecture

```text
                          Client Request
                                │
                                ▼
                  FastAPI Translation API  (translation_gateway/app.py)
              request id · CORS · gzip · orjson · X-Process-Time-Ms
                                │
                                ▼
                   Request validation + size limits
              (max characters per item, max items per batch)
                                │
                                ▼
                     LRU Translation Cache  ── hit ──┐
                     (text + source + target)        │
                                │ miss               │
                                ▼                    │
              Language Detection (LangDetect)        │
        skipped when the caller sends source_language│
                                │                    │
                                ▼                    │
                Model Registry — route resolution    │
              breadth-first search over installed    │
              pairs; direct edge preferred, else     │
              a pivot chain (de→en→fr), max hops     │
                                │                    │
          ┌─────────────────────┼─────────────────────┐
          │                     │                     │
          ▼                     ▼                     ▼
    direct pair            pivot hop 1           pivot hop 2
    (e.g. de-en)           (e.g. de-en)          (e.g. en-fr)
          └─────────────────────┼─────────────────────┘
                                │
                                ▼
                  Sentence Segmenter + batching
        long inputs split into sentences; batch items sharing
        a source language are collapsed into one model call
                                │
                                ▼
                  Lazy Model Loader (thread-safe)
        loads on first use, warms up, keeps the model resident
                                │
                                ▼
          CTranslate2 + INT8 Quantized Inference
        int8 on CPU · int8_float16 on GPU · no global lock
                                │
                                ▼
             Glossary Normalization Layer (optional)
             TRANSLATION_GLOSSARY_PATH, off by default
                                │                    │
                                ▼                    │
                      Cache store  ◄─────────────────┘
                                │
                                ▼
        JSON Translation Response — text, route, models,
        token/segment counts, cached flag, per-stage timings
```

The pipeline is language-agnostic end to end: detection is not restricted to a fixed
set, and what can actually be served is decided by the registry from whatever models
are present under `TRANSLATION_MODEL_ROOT`. `GET /v1/languages`, `GET /health` and
`GET /v1/stats` read the same registry, loader and cache objects the translate path
uses.

---

## Quick start

```bash
pip install -r requirements.txt
```

Convert at least one model (needs the extra conversion dependencies):

```bash
pip install -r requirements-convert.txt
```

```bash
python scripts/convert_models.py Helsinki-NLP/opus-mt-de-en Helsinki-NLP/opus-mt-fr-en
```

Run it:

```bash
uvicorn translation_gateway.app:app --host 0.0.0.0 --port 8000
```

Interactive docs: `http://localhost:8000/docs`

---

## The API

### `POST /v1/translate`

Request — only `text` is required:

```json
{
  "text": "Wo ist meine Sendung?",
  "source_language": "de",
  "target_language": "en"
}
```

| Field | Required | Meaning |
|---|---|---|
| `text` | yes | The text to translate. `query` is accepted as an alias. |
| `source_language` | no | ISO 639-1 code. Omit to auto-detect. |
| `target_language` | no | ISO 639-1 code. Defaults to `TRANSLATION_DEFAULT_TARGET` (`en`). |

Response:

```json
{
  "request_id": "8f2c1e64-...",
  "source_text": "Wo ist meine Sendung?",
  "translated_text": "Where is my shipment?",
  "source_language": "de",
  "source_language_name": "German",
  "target_language": "en",
  "target_language_name": "English",
  "detected": false,
  "detection_confidence": null,
  "route": ["de-en"],
  "models": ["Helsinki-NLP/opus-mt-de-en"],
  "character_count": 21,
  "source_token_count": 7,
  "segment_count": 1,
  "cached": false,
  "timing": {
    "detection_ms": 0.0,
    "translation_ms": 41.912,
    "normalization_ms": 0.004,
    "total_ms": 42.104
  },
  "translation_time_ms": 42.104,
  "translation_time_seconds": 0.042104
}
```

**Time taken** is reported three ways: `translation_time_ms` and
`translation_time_seconds` for the total, `timing` for the per-stage breakdown, and
an `X-Process-Time-Ms` response header covering the full HTTP round trip.

```bash
curl -s -X POST http://localhost:8000/v1/translate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Wo ist meine Sendung?"}'
```

### `POST /v1/translate/batch`

Items that share a source language are translated in **one** model call, which is
substantially faster than the equivalent sequence of single requests.

```json
{ "texts": ["Wo ist meine Sendung?", "Bonjour tout le monde"], "target_language": "en" }
```

Returns `results` (one full translation object per item, in input order) plus
`translation_time_ms` for the batch as a whole.

### Other endpoints

| Endpoint | Purpose |
|---|---|
| `GET /v1/languages` | Installed pairs, which are resident in memory, whether pivoting is on |
| `GET /health` | Liveness/readiness, device, model counts, uptime |
| `GET /v1/stats` | Runtime config plus cache hit/miss counters |
| `POST /v1/cache/clear` | Drop every cached translation |
| `POST /translate` | Deprecated alias of `/v1/translate`, kept for existing clients |

Errors are uniform: `{"error": "...", "message": "...", "request_id": "..."}` with
`400` (undetectable or unroutable language), `413` (input too large), `422`
(malformed body), `503` (model unavailable).

---

## Adding languages

There is no language list in the code. Every directory under the model root holding a
`model.bin` becomes a usable translation edge:

```text
models/ct2/
  de-en/      # source-target, ISO 639-1
  fr-en/
  en-fr/
  mul-en/     # "mul" is a wildcard source: any language into English
```

So adding Japanese is one command and a restart:

```bash
python scripts/convert_models.py Helsinki-NLP/opus-mt-ja-en
```

Presets are available for common sets:

```bash
python scripts/convert_models.py --preset legacy        # de, hi, ar into English
python scripts/convert_models.py --preset european
python scripts/convert_models.py --preset multilingual  # mul-en and en-mul
```

If a model id does not encode its languages, name the pair yourself with
`--pair <source>-<target>`.

### Pivot routing

With `de-en` and `en-fr` installed, a request for German → French is served by
chaining both models; the `route` field in the response shows what happened. Routing
is a breadth-first search, so the shortest chain always wins and direct models are
always preferred. Set `TRANSLATION_ENABLE_PIVOT=false` to serve only direct pairs.

---

## Domain terminology (optional)

The gateway applies no vocabulary of its own. To enforce house terminology, point it
at a JSON glossary of `{"phrase": "replacement"}`:

```bash
TRANSLATION_GLOSSARY_PATH=glossaries/logistics.json uvicorn translation_gateway.app:app
```

`glossaries/logistics.json` contains the logistics vocabulary this service previously
applied to every response; it is now opt-in.

---

## Configuration

Everything is environment-driven, with working defaults.

| Variable | Default | Purpose |
|---|---|---|
| `TRANSLATION_MODEL_ROOT` | `models/ct2` | Where converted models live |
| `TRANSLATION_DEVICE` | `auto` | `cpu`, `cuda`, or auto-detect |
| `TRANSLATION_COMPUTE_TYPE` | `int8` / `int8_float16` on GPU | Quantization at load time |
| `TRANSLATION_BEAM_SIZE` | `2` | Lower is faster; `1` is greedy |
| `TRANSLATION_MAX_BATCH_SIZE` | `32` | Segments per model call |
| `TRANSLATION_INTER_THREADS` | `min(4, cpus/2)` | Concurrent translations per model |
| `TRANSLATION_INTRA_THREADS` | `0` (auto) | Threads within one translation |
| `TRANSLATION_DEFAULT_TARGET` | `en` | Target when the caller omits one |
| `TRANSLATION_LAZY_LOAD` | `true` | Load models on first use |
| `TRANSLATION_PRELOAD_PAIRS` | — | Comma-separated pairs to load at startup anyway |
| `TRANSLATION_WARMUP` | `true` | Throwaway pass after load |
| `TRANSLATION_CACHE_SIZE` | `2048` | LRU entries; `0` disables |
| `TRANSLATION_ENABLE_PIVOT` | `true` | Allow chained routes |
| `TRANSLATION_MAX_ROUTE_HOPS` | `2` | Longest chain the router will build |
| `TRANSLATION_GLOSSARY_PATH` | — | Optional glossary JSON |
| `TRANSLATION_MAX_INPUT_CHARACTERS` | `20000` | Per-item limit |
| `TRANSLATION_MAX_BATCH_ITEMS` | `64` | Items per batch request |
| `TRANSLATION_SEGMENT_THRESHOLD` | `220` | Inputs longer than this are segmented |
| `TRANSLATION_DETECTION_MIN_CONFIDENCE` | `0.0` | Reject low-confidence detections |
| `TRANSLATION_CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `LOG_LEVEL` | `INFO` | Structured JSON logs to stdout |

---

## Performance

What was changed and why it matters:

| Optimization | Effect |
|---|---|
| **Lazy model loading** | Startup no longer scales with the number of installed languages; memory tracks the languages actually requested. `TRANSLATION_PRELOAD_PAIRS` opts back in per pair. |
| **No global inference lock** | The previous per-model mutex serialised every request. `ctranslate2.Translator` is thread-safe, so requests now overlap; parallelism is governed by `inter_threads`. |
| **Batched inference** | Long inputs are split into sentences and all segments go through in one `translate_batch` call. Batch requests group items by language so N texts cost one model call, not N. |
| **LRU response cache** | Repeat inputs skip the model entirely. `cached: true` marks those responses; hit rate is on `/v1/stats`. |
| **Beam size 2** | Down from 4. Roughly halves decode time at negligible quality cost for short inputs; raise it if you prefer quality. |
| **Sentence segmentation** | Keeps every sequence short, so long inputs no longer risk silent truncation at `max_decoding_length`. |
| **torch removed from runtime** | It was only ever needed to *convert* models. The serving image drops ~2.5 GB. |
| **orjson + gzip** | Faster serialisation and smaller responses, most noticeable on batch calls. |
| **Model warmup** | A throwaway pass after load, so the first real request does not pay allocation cost. |

Models stay INT8-quantized (`int8` on CPU, `int8_float16` on GPU). A converted
OPUS-MT pair is about 77 MB on disk including its tokenizer, so language coverage is
cheap to add.

Measured on this machine (CPU, `int8`, `opus-mt-de-en`, beam size 2):

| Scenario | Result |
|---|---|
| Single short sentence | ~80-250 ms |
| Repeat of the same input | ~4 ms (cache hit, ~50x faster) |
| 20 texts, one at a time | ~4400 ms |
| The same 20 texts in one batch call | ~1000 ms (**4.4x faster**) |

---

## Project structure

```text
translation_gateway/
├── api/
│   ├── dependencies.py       # request id, service injection
│   ├── exception_handlers.py # uniform error envelope
│   └── routes.py             # endpoints
├── core/
│   ├── config.py             # env-driven settings
│   ├── exceptions.py         # errors carry their own status + code
│   ├── logging.py            # structured JSON logging
│   └── state.py
├── schemas/                  # request/response models
├── translator/
│   ├── cache.py              # thread-safe LRU
│   ├── detector.py           # language identification
│   ├── languages.py          # ISO 639 tables
│   ├── loader.py             # lazy, thread-safe model loading
│   ├── normalizer.py         # optional glossary
│   ├── registry.py           # model discovery + route search
│   ├── segmenter.py          # sentence splitting
│   └── translator.py         # orchestration + timings
└── app.py                    # app factory, middleware, lifespan
```

---

## Migrating from the logistics-only version

The old `POST /translate` with `{"query": "..."}` still works and still returns
`translation_time_ms`. Three things changed:

- `source_language` is now an ISO code (`"de"`); the old display name moved to
  `source_language_name` (`"German"`).
- Logistics term substitution is opt-in via `TRANSLATION_GLOSSARY_PATH`.
- `query_token_length` was renamed `source_token_count`.

Language coverage is no longer fixed at German, Hindi and Arabic — convert whichever
models you need. `python scripts/convert_models.py --preset legacy` reproduces the
original three.
