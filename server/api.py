from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

from server.schemas import GenerateRequest, GenerateResponse
from server.runtime import InferenceRuntime
from server.generation import generate

runtime = InferenceRuntime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await runtime.batcher.start()
    yield
    await runtime.batcher.stop()


app = FastAPI(
    title="Chord Transformer Inference Server",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": runtime.device,
        "vocab_size": runtime.tokenizer.vocab_size,
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate_endpoint(req: GenerateRequest):
    try:
        if req.enable_batching and req.use_cache:
            generated = await runtime.batcher.submit(
                prompt=req.prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
            )
        else:
            generated = generate(
                model=runtime.model,
                tokenizer=runtime.tokenizer,
                prompt=req.prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                device=runtime.device,
                use_cache=req.use_cache,
            )

        return GenerateResponse(generated=generated)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
