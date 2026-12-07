"""Symmetric decomposition of measured wall-time contributions."""


def symmetric_contributions(n, vllm_ttft, vllm_post, vllm_concurrency, sibyl_ttft, sibyl_post, sibyl_concurrency):
    weight = n * (1 / vllm_concurrency + 1 / sibyl_concurrency) / 2
    total_duration = vllm_ttft + vllm_post + sibyl_ttft + sibyl_post
    return (weight * (vllm_ttft - sibyl_ttft),
            weight * (vllm_post - sibyl_post),
            n * total_duration / 2 * (1 / vllm_concurrency - 1 / sibyl_concurrency))
