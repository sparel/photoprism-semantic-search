# photoprism-semantic-search

Search your own PhotoPrism library by describing a scene, *"a waterfall
surrounded by green mountains"*, with everything running locally.

This is the companion repository to a write-up about a home setup. It is
a trimmed, self-contained version of two private repositories. It is not a
product: expect to read the code and adapt paths to your setup.

```
NAS (read-only) ──> PhotoPrism ──(captions, labels)──> local vision LLM (OpenAI-compatible)
                        │
                        ├── worker ──> SigLIP  (image → 768-d `visual`)
                        │          └─> BGE-M3  (caption → 1024-d `caption`)
                        │                 │
                        │                 v
                        │              Qdrant: one point per photo, two named vectors
                        │                 ^
browser ──> search app ─┴─────────────────┘  visual / caption / hybrid (RRF)
```

## What is in here

| Path | What |
| --- | --- |
| `config/vision.yml` | PhotoPrism caption and labels prompts written for search |
| `config/litellm.yaml` | LiteLLM alias with `enable_thinking: false` for a reasoning vision model, plus an embeddings alias |
| `services/siglip/` | SigLIP FastAPI service; Dockerfile pinned to `pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime` + transformers 4.51.3, which still supports Pascal GPUs (GTX 10xx) |
| `compose.yaml` | Qdrant, the search app, and (profile `gpu`) SigLIP and BGE-M3 on llama.cpp |
| `photosearch/` | Resumable enrichment worker, nightly job and CLI |
| `photosearch/web/` | Read-only FastAPI search app: visual, caption and hybrid search, server-side thumbnails |
| `scripts/` | `nightly.sh` for cron and a crontab example |
| `docs/index-contract.md` | Qdrant schema, uuid5 point-ID rule, payload, stage fingerprints, RRF |
| `docs/gpu-embeddings.md` | Pascal compatibility notes and the llama.cpp BGE-M3 command |
| `docs/caption-label-cleanup.md` | PhotoPrism caption-label cleanup, **documented only** |
| `tests/` | RRF, invalid vectors, safe thumbnails, request shapes, worker resume |

Not included: credentials, host names, photo data, model weights, the
version-specific database cleanup as a runnable script, or any authentication
beyond a network allowlist.

## Requirements

- PhotoPrism (Docker) with your library indexed, and a PhotoPrism access token
  that can read photos.
- Docker with Compose v2. For the GPU services: an NVIDIA GPU and the NVIDIA
  Container Toolkit (or Docker Desktop with WSL2 GPU support). SigLIP also runs
  on CPU for a small test.
- Python 3.11+ on the host that runs the worker. It must be able to read the
  photo files (the originals and PhotoPrism's `storage/sidecar` folder).
- Optional, for AI captions and labels: an OpenAI-compatible endpoint serving a
  vision model (vLLM, Ollama, LiteLLM in front of either).

## Walkthrough

### 1. Configure

```bash
git clone https://github.com/sparel/photoprism-semantic-search.git
cd photoprism-semantic-search
cp .env.example .env
mkdir -m 700 secrets
```

Edit `.env`: at least `PHOTOPRISM_URL`, `ORIGINALS_ROOT` and `SIDECAR_ROOT`
(host paths). Put the PhotoPrism token in `secrets/photoprism_token`
(created in PhotoPrism under *Settings → Account → Apps and Devices*, or with
`photoprism auth add`; read access to photos is enough for the worker).

### 2. Start Qdrant and the embedding services

```bash
docker compose --profile gpu up -d --build qdrant siglip bge-m3
curl -s http://localhost:8083/health          # SigLIP: dimension 768
curl -s http://localhost:8082/health          # llama.cpp: {"status":"ok"} once the model is loaded
```

The first start downloads the SigLIP weights and the BGE-M3 GGUF into Docker
volumes. If the embedding services run on a different machine, start only
`qdrant` here and set `SIGLIP_URL`, `EMBEDDINGS_URL` and the `WEB_*` URLs in
`.env` to that machine. Details and checks: [docs/gpu-embeddings.md](docs/gpu-embeddings.md).

### 3. Create the collection

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m photosearch init-collection
```

This creates `visual` (768, Cosine) and `caption` (1024, Cosine) and never
recreates an existing collection.

### 4. Optional: local AI captions and labels

Captions make the `caption` vector useful; without them you still get visual
search.

1. Copy `config/vision.yml` to PhotoPrism's `storage/config/vision.yml`.
2. In the **photoprism** service of PhotoPrism's compose file (not the
   database service), set `OPENAI_BASE_URL` to your OpenAI-compatible endpoint
   and `OPENAI_API_KEY` to its key.
3. If you use a reasoning model, add a dedicated route with thinking disabled,
   as in `config/litellm.yaml`. A caption does not need an inner monologue.
4. Restart PhotoPrism and check `docker exec <container> photoprism vision ls`.
5. Set `PHOTOPRISM_CONTAINER=<container name>` in `.env`. The worker then fills
   missing captions and runs the labels model once per photo through
   `docker exec`, so the worker needs Docker access.

Try five photos first and read the results:

```bash
docker exec <container> photoprism vision run --models=caption --count=5
```

PhotoPrism also derives labels from caption *words*. If that floods your label
list, see [docs/caption-label-cleanup.md](docs/caption-label-cleanup.md).

### 5. Enrich

```bash
.venv/bin/python -m photosearch enrich                       # plan only: prints what it would do
.venv/bin/python -m photosearch enrich --apply --limit 5     # five photos
.venv/bin/python -m photosearch status                       # schema + photo count
.venv/bin/python -m photosearch enrich --apply               # the rest
```

Progress lives in `state/worker.sqlite3`. Interrupt at any time; the next run
resumes, and unchanged photos cost one PhotoPrism API read each. Photos that
already have valid vectors are adopted, not re-embedded. To regenerate a
stage on purpose, bump `VISUAL_REVISION`, `CAPTION_REVISION` or
`LABELS_REVISION`.

### 6. Search

```bash
docker compose up -d --build web
```

Open <http://localhost:8090>. Each result links to the photo in PhotoPrism
(`PHOTOPRISM_PUBLIC_URL`), where your browser uses its own PhotoPrism login.

### 7. Every night

```bash
crontab -e     # add the line from scripts/crontab.example, with your path
```

`scripts/nightly.sh` runs `photosearch nightly --apply`, which:

1. refuses to run if the originals folder is missing or empty (an unmounted NFS
   share looks exactly like an empty folder); with `EXPECTED_MOUNT_SOURCE` set
   it also checks the actual read-only mount source;
2. takes a Qdrant snapshot and, with `PHOTOPRISM_CONTAINER` set, a PhotoPrism
   database backup (`photoprism backup -i`);
3. runs a normal `photoprism index` to pick up new files;
4. runs the worker for new or unfinished photos.

A lock in `state/` prevents a manual run and the scheduled run from
overlapping. Logs go to `state/logs/`. Snapshots and backups are not pruned.

## Security notes

- The search app has **no user login**. It allows clients from
  `ALLOWED_NETWORKS` (localhost by default) and checks the `Host` header. It
  does not apply PhotoPrism's per-user permissions or private flags: anyone who
  can reach it can see every indexed photo's thumbnail and caption. Do not
  expose it to the internet.
- The browser only sees point IDs, never file paths or keys. Thumbnails are
  rendered server-side from the read-only mounts, confined to the two roots,
  JPEG only, EXIF stripped.
- Upstream error bodies are never relayed to the browser.
- The web container runs read-only, non-root, with all capabilities dropped.
- `.env`, `secrets/` and `state/` (which holds UIDs and captions) are
  git-ignored.

## Tests

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
docker build --target test .        # same suite in Linux, including the symlink test
```

No live services are needed; upstreams are faked.

## Models and licenses

The code in this repository is MIT licensed (see `LICENSE`). Models are
downloaded at runtime under their own licenses; check them before use:

- SigLIP: [google/siglip-base-patch16-512](https://huggingface.co/google/siglip-base-patch16-512)
- BGE-M3: [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3), GGUF build
  [gpustack/bge-m3-GGUF](https://huggingface.co/gpustack/bge-m3-GGUF)
- Caption/label model in the original setup:
  [Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B);
  any OpenAI-compatible vision model can take its place.

PhotoPrism, Qdrant, LiteLLM and llama.cpp are separate projects with their own
licenses.
