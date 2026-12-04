# Production Reference: Deterministic LLM Evaluation Harnesses

This document describes how a local single-benchmark harness scales to production model evaluation suites (`lm-evaluation-harness`, `lighteval`, `inspect_ai`) across multi-GPU inference clusters.

## Reference Scale Comparison

| Setting | Local Benchmark (`Qwen2.5-0.5B`) | Production Evaluation Suite (`7B–70B+`) |
| --- | --- | --- |
| **Tasks** | GSM8K (answer NLL/PPL + exact match + latency) | MMLU-Pro, GSM8K, MATH-500, LiveCodeBench, IFEval, GPQA, domain evals |
| **Inference Engine** | PyTorch greedy `generate()` (`batch_size=1`) | vLLM / SGLang continuous batching + tensor parallelism (`TP=2..8`) |
| **Sample Size ($n$)** | `100` (Wilson 95% CI $\approx \pm 8\text{–}9\%$) | `1,000–14,000` (Wilson 95% CI $\le \pm 1\text{–}2\%$) |
| **Decoding** | Greedy (`temperature=0`, deterministic) | Greedy (`pass@1`) + sampled (`temperature=0.6`, `pass@k` / `avg@k`) |
| **Telemetry** | Per-example JSONL + p50/p95 latency + peak VRAM | Per-example Parquet traces, TTFT, ITL, TPOT, cost per 1M tokens |

## Statistical Significance Math (Wilson Score Interval)

When comparing two checkpoints on $n$ binary exact-match questions with observed accuracy $\hat{p} = k / n$, a 95% confidence interval ($z = 1.96$) has approximate half-width:

$$\Delta_{95\%} \approx 1.96 \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}$$

- At $n = 32$ and $\hat{p} = 0.28$: $\Delta_{95\%} \approx \pm 15.6\%$ (only massive jumps are distinguishable from noise).
- At $n = 100$ and $\hat{p} = 0.30$: $\Delta_{95\%} \approx \pm 9.0\%$.
- At $n = 1,319$ (full GSM8K test set) and $\hat{p} = 0.30$: $\Delta_{95\%} \approx \pm 2.5\%$.
- To detect a real $2\%$ accuracy gain reliably, use paired tests (McNemar's test on the exact same per-example `predictions.jsonl`!) alongside continuous log-likelihood / perplexity.

## Operational Considerations

- **Always persist per-example predictions (`predictions.jsonl`):** Aggregate accuracy hides whether a checkpoint regressed on math reasoning or merely broke output formatting (`#### 42`).
- **Pin prompt templates and tokenizer revisions:** A single trailing newline or chat-template change can shift zero-shot GSM8K accuracy by 5–15 points without touching model weights.
- **Separate capability evals from latency benchmarks:** Run warmup iterations before timing `p50`/`p95` latency and keep batch size, prompt length, and output length fixed across compared engines.
