# Pinned Assets and Model Lineage

Every model and dataset used in this course must satisfy three requirements:

1. **Ungated:** Downloadable anonymously with no access tokens or click-through agreements.
2. **Explicitly permissive license:** Apache-2.0, MIT, BSD, or CC-BY (no non-commercial or gated licenses).
3. **Commit-pinned:** Referenced by an exact Hugging Face commit SHA in protocol configs so runs remain reproducible even if upstream repos change.

## Unified LLM Model Lineage

All LLM modification protocols (LoRA, Post-Training Quantization, and subsequent SFT, QLoRA, DPO, Pruning, and Distillation protocols) reuse the **Qwen2.5** Apache-2.0 family:

| Role | Repository | License | Gated | Pinned Revision (SHA) | Size |
| --- | --- | --- | --- | --- | --- |
| **Primary 8GB Base Model** | `Qwen/Qwen2.5-0.5B` | Apache-2.0 | No | `060db6499f32faf8b98477b0a26969ef7d8b9987` | ~988 MB (`safetensors`) |
| **Larger / Teacher Model** | `Qwen/Qwen2.5-1.5B` | Apache-2.0 | No | `8faed761d45a263340a0528343f099c05c9a4323` | ~3.09 GB (`safetensors`) |
| **Instruct Specialist (Merging)** | `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 | No | `7ae557604adf67be50417f59c2c2f167def9a775` | ~988 MB (`safetensors`) |
| **Dolphin3.0 Specialist (Merging)** | `dphn/Dolphin3.0-Qwen2.5-0.5B` | Apache-2.0 | No | `f41a6b451e746c75992623d8d4548ed29438ff34` | ~988 MB (`safetensors`) |

### Why Qwen2.5-0.5B / 1.5B?

- **Permissive & ungated:** Pure Apache-2.0 license with no token setup required.
- **8GB VRAM headroom:** `Qwen2.5-0.5B` runs in fp16/bf16 on an 8GB GPU with plenty of headroom for gradients, LoRA adapters, and KV cache, and still runs fast enough on CPU for sub-2-minute `smoke` tests.
- **Scale pairing:** `Qwen2.5-1.5B` shares the exact same architecture and tokenizer as `0.5B`, enabling clean teacher–student distillation and scale comparisons later in the curriculum.

## Pinned Datasets

| Protocol / Role | Repository | Subset | License | Gated | Pinned Revision (SHA) |
| --- | --- | --- | --- | --- | --- |
| **Supervised Training (Pilot 1)** | `zalando-datasets/fashion_mnist` | `default` | MIT | No | `531be5e2ccc9dba0c201ad3ae567a4f3d16ecdd2` |
| **Shared LLM Task & Eval Benchmark** | `openai/gsm8k` | `main` | MIT | No | `740312add88f781978c0658806c59bc2815b9866` |
| **Preference Alignment (DPO)** | `Intel/orca_dpo_pairs` | `default` (`orca_rlhf.jsonl`) | Apache-2.0 | No | `624952e3f420ae18d88b31977ee2ea436c833abb` |

### Why `openai/gsm8k` as the Shared LLM Benchmark?

- **MIT licensed & compact:** ~5 MB download (`7,473` train / `1,319` test grade-school math word problems).
- **Dual metrics:** Supports both continuous cross-entropy loss / perplexity evaluation (fast, sensitive to small adapter or quantization shifts even on tiny slices) and verifiable exact-match numeric answers (`#### <number>`).
- **Cross-protocol comparability:** Reusing the exact same pinned model SHA and dataset SHA across LoRA, PTQ, SFT, QLoRA, and Pruning guarantees fair before/after deltas.
