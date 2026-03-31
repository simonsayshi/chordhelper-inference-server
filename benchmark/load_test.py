import asyncio
import time
import statistics

import httpx


URL = "http://127.0.0.1:8000/generate"

REQUEST = {
    "prompt": ["C", "Am", "F"] * 32,
    "max_new_tokens": 128,
    "temperature": 0.8,
    "top_k": 5,
    "enable_batching": True,
    "use_cache": True,
}


async def worker(client, use_cache):

    payload = REQUEST.copy()
    payload["use_cache"] = use_cache

    start = time.time()

    r = await client.post(URL, json=payload)

    latency = time.time() - start

    if r.status_code != 200:
        print("error:", r.text)

    return latency


async def run_benchmark(concurrency=1, requests=50, use_cache=True):

    latencies = []

    async with httpx.AsyncClient(timeout=60.0) as client:

        # ⭐ wall-clock start
        bench_start = time.time()

        for _ in range(requests):

            tasks = [worker(client, use_cache) for _ in range(concurrency)]

            results = await asyncio.gather(*tasks)

            latencies.extend(results)

        # ⭐ wall-clock end
        bench_end = time.time()

    wall_clock = bench_end - bench_start

    p50 = statistics.median(latencies)
    p95 = statistics.quantiles(latencies, n=100)[94]

    total_requests = len(latencies)
    total_tokens = total_requests * REQUEST["max_new_tokens"]

    throughput = total_tokens / wall_clock

    mode = "KV_CACHE" if use_cache else "NAIVE"

    print("\n==============================")
    print(f"Mode: {mode}")
    print(f"Concurrency: {concurrency}")
    print(f"Total requests: {total_requests}")
    print(f"Wall-clock time: {wall_clock:.3f}s")
    print(f"P50 latency: {p50:.4f}s")
    print(f"P95 latency: {p95:.4f}s")
    print(f"Throughput: {throughput:.2f} tokens/sec")


async def main():

    for mode in [True]:

        for c in [1, 2, 4, 8]:

            await run_benchmark(concurrency=c, use_cache=mode)


if __name__ == "__main__":
    asyncio.run(main())
