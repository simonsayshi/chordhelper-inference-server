# Transformer Inference Server

A production-style decoder-only Transformer inference server for chord sequence generation.

## Goals

- autoregressive token-by-token generation
- KV cache optimization
- benchmark with latency and throughput

## Current Progress

- [x] repo bootstrap
- [ ] autoregressive generation
- [ ] KV cache
- [ ] FastAPI server
- [ ] benchmark
- [ ] Vast.ai deployment

## Running Server:
uvicorn server.api:app --host 0.0.0.0 --port 8000