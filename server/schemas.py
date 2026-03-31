from pydantic import BaseModel, Field
from typing import List


class GenerateRequest(BaseModel):
    prompt: List[str]
    max_new_tokens: int = Field(default=16, ge=1, le=128)
    temperature: float = Field(default=1.0, gt=0.0, le=5.0)
    top_k: int = Field(default=5, ge=1, le=100)
    use_cache: bool = True
    enable_batching: bool = True


class GenerateResponse(BaseModel):
    generated: List[str]