import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List

from server.generation import generate_cached_batch


@dataclass
class PendingGenerateRequest:
    prompt: List[str]
    max_new_tokens: int
    temperature: float
    top_k: int
    future: asyncio.Future
    enqueued_at: float = field(default_factory=time.perf_counter)


class DynamicBatcher:
    def __init__(self, runtime, max_batch_size: int = 8, max_wait_ms: int = 10):
        self.runtime = runtime
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.queue: asyncio.Queue = asyncio.Queue()
        self.worker_task = None

    async def start(self):
        if self.worker_task is None:
            self.worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self):
        if self.worker_task is not None:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass
            self.worker_task = None

    async def submit(
        self,
        prompt: List[str],
        max_new_tokens: int,
        temperature: float,
        top_k: int,
    ) -> List[str]:
        loop = asyncio.get_running_loop()
        ## Make sure the future is created in the same event loop as the worker
        future = loop.create_future()
        req = PendingGenerateRequest(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            future=future,
        )
        await self.queue.put(req)
        return await future

    async def _worker_loop(self):
        while True:
            first = await self.queue.get()
            batch = [first]
            deadline = asyncio.get_running_loop().time() + self.max_wait_ms / 1000.0

            while len(batch) < self.max_batch_size:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self.queue.get(), timeout=timeout)
                    batch.append(nxt)
                except asyncio.TimeoutError:
                    break

            await self._process_batch(batch)

    async def _process_batch(self, batch: List[PendingGenerateRequest]):
        grouped = defaultdict(list)

        # 只有参数一致的请求才能进同一个生成 batch
        for req in batch:
            key = (req.max_new_tokens, req.temperature, req.top_k)
            grouped[key].append(req)

        for (max_new_tokens, temperature, top_k), group in grouped.items():
            prompts = [req.prompt for req in group]

            try:
                results = generate_cached_batch(
                    model=self.runtime.model,
                    tokenizer=self.runtime.tokenizer,
                    prompts=prompts,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    device=self.runtime.device,
                )
                for req, result in zip(group, results):
                    if not req.future.done():
                        req.future.set_result(result)
            except Exception as e:
                for req in group:
                    if not req.future.done():
                        req.future.set_exception(e)
