# Embedding services on an older NVIDIA GPU

Both embedding models are small. The original setup ran them side by side on a
GeForce GTX 1080 Ti (Pascal, 11 GB) in Docker under WSL2, using about 4.4 GB
together. One batch of 100 photos received both embeddings in about 93 seconds,
including reading files from a NAS and writing to Qdrant.

## Three layers that must agree

1. **Driver.** Under WSL2 the GPU comes from the *Windows* NVIDIA driver. Do not
   install a Linux GPU driver inside WSL. On native Linux, install the driver
   and the NVIDIA Container Toolkit as usual.
2. **CUDA runtime in the container.** Independent of the CUDA version that
   `nvidia-smi` advertises for the driver; a driver reporting CUDA 13 runs CUDA
   12 containers fine.
3. **Framework build.** The binary must still contain kernels for your GPU
   architecture. Pascal is compute capability 6.1.

| Component | Works on Pascal | Notes |
| --- | --- | --- |
| PyTorch 2.7.1, CUDA 12.6 build | yes | `pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime` |
| PyTorch CUDA 12.8 builds | no | sm_60/61 kernels dropped |
| CUDA 13 toolchains | no | no longer compile for these GPUs |
| transformers 4.51.3 | yes | used with the image above |

Once something works on an old card, pin it by version **and digest** and keep
`latest` away from it.

## SigLIP service

`services/siglip` is a FastAPI app with `/embed/image`, `/embed/text` and
`/health`; both routes return 768 values. Build and smoke-test:

```bash
docker compose --profile gpu up -d --build siglip
curl -s http://localhost:8083/health
curl -s http://localhost:8083/embed/text -H 'Content-Type: application/json' \
  -d '{"text":"a waterfall"}' | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["embedding"]))'
curl -s http://localhost:8083/embed/image -F file=@some-photo.jpg \
  | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["embedding"]))'
```

Without a GPU it falls back to CPU; slower, but fine for a small test library.

## BGE-M3 with llama.cpp

BGE-M3 runs in llama.cpp's CUDA server from a Q8_0 GGUF build, with CLS pooling
(BGE-M3's dense embedding is the CLS token):

```bash
llama-server -hf gpustack/bge-m3-GGUF:Q8_0 --alias BAAI/bge-m3 \
  --embedding --pooling cls --n-gpu-layers 99
```

`compose.yaml` runs the same command in the `bge-m3` service (port 8082 on the
host, 8080 inside). It serves an OpenAI-compatible `POST /v1/embeddings`:

```bash
curl -s http://localhost:8082/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-m3","input":"a waterfall"}' \
  | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["data"][0]["embedding"]))'   # 1024
```

For a Pascal card, use a llama.cpp image built against CUDA 12. The compose
file defaults to `ghcr.io/ggml-org/llama.cpp:server-cuda12`; avoid
`server-cuda13`, because CUDA 13 dropped Pascal support, and prefer the
explicit `server-cuda12` tag over the generic `server-cuda` in case that tag
moves to CUDA 13. Pin the digest you tested via `LLAMA_CPP_IMAGE` in `.env`. Point the health check
at the port the server actually listens on inside the container.

Any other server that returns 1024-value BGE-M3 dense vectors from an
OpenAI-compatible `/embeddings` route works too (set `EMBEDDINGS_URL` and
`EMBEDDINGS_MODEL`). Do not mix models: queries and captions must be embedded
by the same model and quantization.
