# Concepts, Lineage & Reading Guide

A concise, zero-bloat companion to the 12 runnable protocols. Each entry captures **what broke before this method existed**, the **single engineering insight** that solved it, and **3–4 durable primary sources** worth reading when you want deeper theory — without cluttering the hands-on protocol READMEs.

---

## Track 1 — Foundations

### 1. Supervised Training (`protocols/creation/supervised-training`)

**Engineering Lineage:** Early deep neural networks suffered from vanishing/exploding gradients at initialization and brittle interaction between $L_2$ regularization and adaptive per-parameter learning rates in Adam. Combining variance-preserving Kaiming initialization (He et al., 2015) with decoupled weight decay (**AdamW**, Loshchilov & Hutter, 2017) stabilized standard supervised loops across both vision and language models.

- [Delving Deep into Rectifiers (He et al., 2015)](https://arxiv.org/abs/1502.01852) — Derives Kaiming initialization so ReLU activations preserve signal variance across depth.
- [Decoupled Weight Decay Regularization / AdamW (Loshchilov & Hutter, 2017)](https://arxiv.org/abs/1711.05101) — Explains why classic $L_2$ penalty inside Adam's adaptive denominator misbehaves and how decoupling fixes generalization.
- [PyTorch Autograd Mechanics](https://docs.pytorch.org/docs/stable/autograd.html) — Authoritative reference for dynamic computation graphs, `torch.no_grad()`, and gradient accumulation.

### 4. Evaluation Harness (`protocols/supporting/evaluation-harness`)

**Engineering Lineage:** Ad-hoc benchmark scripts routinely mislead teams through unweighted batch-loss averaging, fragile regex answer parsing, and trusting 1–2 point accuracy swings on tiny test slices. Modern evaluation harnesses separate continuous token-weighted likelihood from discrete task exact match, persist per-example traces for error auditing, and attach confidence intervals before claiming wins.

- [Training Verifiers to Solve Math Word Problems / GSM8K (Cobbe et al., 2021)](https://arxiv.org/abs/2110.14168) — Introduces GSM8K and the `#### <answer>` multi-step arithmetic benchmark used throughout this course.
- [Adding Error Bars to Evals (Miller, 2024)](https://arxiv.org/abs/2411.00640) — Practical statistical guide to confidence intervals, paired model comparisons, and avoiding benchmark noise.
- [EleutherAI `lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness) — Industry-standard open-source reference architecture for reproducible multi-task LLM evaluation.

### 11. Dataset Curation & Filtering (`protocols/supporting/dataset-curation`)

**Engineering Lineage:** Scaling web corpora showed that raw token volume saturates quickly when near-duplicate boilerplate dominates gradient updates and benchmark questions accidentally leak into training splits. Lee et al. (2021) demonstrated that exact and fuzzy MinHash deduplication simultaneously improves validation perplexity, speeds convergence, and reduces verbatim memorization by an order of magnitude.

- [Deduplicating Training Data Makes Language Models Better (Lee et al., 2021)](https://arxiv.org/abs/2107.06499) — Seminal empirical proof that removing exact and near-duplicate text improves both quality and efficiency.
- [The FineWeb Datasets (Penedo et al., 2024)](https://arxiv.org/abs/2406.17557) — Detailed ablation study of URL filtering, MinHashLSH dedup, heuristic quality filters, and classifier curation at 15T-token scale.
- [Dolma: an Open Corpus of Three Trillion Tokens (Soldaini et al., 2024)](https://arxiv.org/abs/2402.00159) — Transparent, open blueprint for multi-stage filtering, decontamination, and data-lineage auditing.

---

## Track 2 — Adaptation & Alignment

### 2. LoRA Fine-Tuning (`protocols/modification/lora-finetuning`)

**Engineering Lineage:** Before LoRA, parameter-efficient methods either inserted extra bottleneck layers (Adapters, adding inference latency) or prepended soft prompt tokens (Prefix-Tuning, consuming context window). Building on Aghajanyan et al.'s (2020) finding that fine-tuning updates live in a surprisingly low intrinsic-dimensional subspace, Hu et al. (2021) factorized $\Delta W = BA$ in parallel with frozen weights so adapters merge cleanly back into $W_0$ with zero inference overhead.

- [LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)](https://arxiv.org/abs/2106.09685) — Original paper establishing $W_0 + \frac{\alpha}{r}BA$, zero-init $B$, and lossless inference merging.
- [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning (Aghajanyan et al., 2020)](https://arxiv.org/abs/2012.13255) — Theoretical foundation showing larger pretrained models need progressively lower-rank updates to adapt.
- [Hugging Face PEFT LoRA Conceptual Guide](https://huggingface.co/docs/peft/conceptual_guides/lora) — Practical reference for target-module selection, adapter merging, and multi-adapter serving.

### 5. Full Fine-Tuning / SFT (`protocols/modification/full-finetuning`)

**Engineering Lineage:** Updating 100% of weights with standard `fp32` AdamW consumes ~16 bytes per parameter in weights, gradients, and two optimizer moments — quickly exhausting single-GPU VRAM. Micikevicius et al. (2017) formalized mixed-precision training with `fp32` master weights (preventing small gradient updates from rounding to zero), while Shazeer & Stern (2018) introduced **Adafactor** to replace full second-moment matrices with rank-1 row/column factors, slashing optimizer memory by >98%.

- [Adafactor: Adaptive Learning Rates with Sublinear Memory Cost (Shazeer & Stern, 2018)](https://arxiv.org/abs/1804.04235) — Derives factored second-moment estimation and RMS-scaled relative step sizes used in our 8GB Full-SFT setup.
- [Mixed Precision Training (Micikevicius et al., 2017)](https://arxiv.org/abs/1710.03740) — Explains why `fp32` master copies are essential to prevent low-precision update underflow.
- [PyTorch Automatic Mixed Precision (`torch.amp`)](https://docs.pytorch.org/docs/stable/amp.html) — Official guide to `bf16`/`fp16` autocast op eligibility and gradient scaling.

### 6. QLoRA Fine-Tuning (`protocols/modification/qlora-finetuning`)

**Engineering Lineage:** Standard LoRA freezes the base weights, yet storing a 7B–70B model in `bf16` still exceeds consumer GPU VRAM before training even begins. Dettmers et al. (2023) observed that pretrained weights follow near-normal distributions and introduced **4-bit NormalFloat (NF4)** — an information-theoretically optimal quantile codebook — plus double-quantized block scales and paged optimizers, matching 16-bit fine-tuning accuracy at ~4× lower base-weight memory.

- [QLoRA: Efficient Finetuning of Quantized LLMs (Dettmers et al., 2023)](https://arxiv.org/abs/2305.14314) — Introduces NF4, double quantization, and paged optimizers with extensive 16-bit vs. 4-bit parity benchmarks.
- [Hugging Face `bitsandbytes` Documentation](https://huggingface.co/docs/bitsandbytes/main/en/index) — Implementation details for `BitsAndBytesConfig`, `nf4` vs. `fp4`, and compute dtypes.

### 7. Direct Preference Optimization / DPO (`protocols/modification/dpo-alignment`)

**Engineering Lineage:** Classic RLHF (InstructGPT, 2022) required training a separate reward model and running online PPO with up to four models resident in memory (policy, reference, reward, critic) — notoriously sensitive to reward hacking and hyperparameters. Rafailov et al. (2023) showed that the closed-form optimal solution to KL-constrained RLHF expresses the reward analytically in terms of $\log(\pi_\theta / \pi_{\text{ref}})$, collapsing RLHF into a single stable binary cross-entropy loss on offline preference pairs.

- [Direct Preference Optimization (Rafailov et al., 2023)](https://arxiv.org/abs/2305.18290) — Derives the Bradley–Terry reparameterization and implicit reward objective.
- [Training Language Models to Follow Instructions with Human Feedback / InstructGPT (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155) — The canonical SFT → Reward Model → PPO pipeline that DPO simplifies.
- [Hugging Face TRL `DPOTrainer` Docs](https://huggingface.co/docs/trl/main/en/dpo_trainer) — Practical guide covering `beta`, reference-free LoRA toggling, and newer variants (IPO, KTO, ORPO).

---

## Track 3 — Compression & Zero-Training Synthesis

### 3. Post-Training Quantization (`protocols/modification/post-training-quantization`)

**Engineering Lineage:** Naive uniform quantization degraded transformer LLMs catastrophically once models crossed ~6B parameters. Dettmers et al. (`LLM.int8()`, 2022) traced this collapse to **emergent activation outlier channels**, which spurred per-group weight-only INT4 methods (**GPTQ** using second-order Hessian error compensation; **AWQ** protecting salient weight channels via activation-aware scaling) that run 4-bit LLMs near lossless on consumer GPUs.

- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale (Dettmers et al., 2022)](https://arxiv.org/abs/2208.07339) — Discovers emergent outlier features in LLMs and why naive per-tensor quantization breaks.
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (Frantar et al., 2022)](https://arxiv.org/abs/2210.17323) — One-shot 3–4 bit quantization via approximate inverse-Hessian weight updates.
- [AWQ: Activation-aware Weight Quantization (Lin et al., 2023)](https://arxiv.org/abs/2306.00978) — Shows protecting just ~1% salient weight channels via per-channel scaling preserves 4-bit quality without overfitting calibration sets.
- [PyTorch `torchao` Repository](https://github.com/pytorch/ao) — Native PyTorch quantization and kernel ecosystem used in our PTQ protocol.

### 9. Weight Pruning (`protocols/modification/weight-pruning`)

**Engineering Lineage:** Classic magnitude pruning (`|W|`) worked on ConvNets but collapsed LLM perplexity because small weights multiplied by massive outlier activations carry critical signal, while second-order methods like SparseGPT required costly Hessian inversions. **Wanda** (Sun et al., 2023) solved unstructured pruning with a single calibration pass scoring $|W_{ij}| \cdot \|X_j\|_2$, and **Minitron** (Muralidharan et al., 2024) showed that pairing structured width/depth pruning with light knowledge distillation recovers frontier quality on standard dense hardware.

- [Wanda: A Simple and Effective Pruning Approach for Large Language Models (Sun et al., 2023)](https://arxiv.org/abs/2306.11695) — Introduces weight-by-activation-norm scoring (`|W| * ||X||_2`) with zero weight updates.
- [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot (Frantar & Alistarh, 2023)](https://arxiv.org/abs/2301.00774) — Second-order Hessian-based one-shot pruning for 50% and 2:4 semi-structured sparsity.
- [Compact Language Models via Pruning and Knowledge Distillation / Minitron (Muralidharan et al., 2024)](https://arxiv.org/abs/2407.14679) — Production blueprint for structured MLP/head pruning healed with short distillation.

### 8. Knowledge Distillation (`protocols/creation/knowledge-distillation`)

**Engineering Lineage:** Training compact models solely on one-hot ground-truth tokens throws away all uncertainty structure over plausible next tokens. Hinton et al. (2015) showed that matching temperature-softened teacher probabilities transfers "dark knowledge" about relative token similarities; for modern generative LLMs, **Gemma 2** (2024) demonstrated logit distillation from a larger teacher consistently outperforms training small models from scratch on raw tokens, while **MiniLLM** (2023) analyzed forward vs. reverse KL mode-covering vs. mode-seeking behavior.

- [Distilling the Knowledge in a Neural Network (Hinton et al., 2015)](https://arxiv.org/abs/1503.02531) — Foundational paper defining temperature-scaled soft targets and the $T^2$ gradient-balance factor.
- [MiniLLM: Knowledge Distillation of Large Language Models (Gu et al., 2023)](https://arxiv.org/abs/2306.08543) — Explains why forward KL over-spreads mass on long generations and how reverse KL sharpens student outputs.
- [Gemma 2 Technical Report (2024)](https://arxiv.org/abs/2408.00118) — Real-world evidence of large-scale teacher-to-student logit distillation beating raw pretraining at 2B–9B scale.

### 10. Model Merging (`protocols/modification/model-merging`)

**Engineering Lineage:** Fine-tuning multiple specialist checkpoints from the same pretrained ancestor often places them inside the same linear loss basin (linear mode connectivity). Ilharco et al. (2022) formalized **Task Arithmetic** ($\tau_i = \theta_i - \theta_0$), but naive summation suffered from sign conflicts and redundant parameter noise. **TIES-Merging** (2023) resolved this with Trim → Elect Sign → Disjoint Mean, while **DARE** (2023) showed you can randomly drop 50–90% of fine-tuning deltas and rescale survivors without hurting accuracy — reducing interference even further.

- [Editing Models with Task Arithmetic (Ilharco et al., 2022)](https://arxiv.org/abs/2212.04089) — Introduces task vectors for adding, interpolating, and negating model capabilities in weight space.
- [TIES-Merging: Resolving Interference When Merging Models (Yadav et al., 2023)](https://arxiv.org/abs/2306.01708) — Diagnoses redundant-delta and opposite-sign interference and introduces the Trim/Elect/Disjoint-Merge algorithm.
- [Language Models are Super Mario / DARE (Yu et al., 2023)](https://arxiv.org/abs/2311.03099) — Introduces Drop And REscale unbiased sparsification of delta parameters before merging.
- [`mergekit` Repository](https://github.com/arcee-ai/mergekit) — Production toolkit for SLERP, TIES, DARE, and layer-wise passthrough merges.

---

## Track 4 — From-Scratch Foundation Creation

### 12. Causal LM Pretraining (`protocols/creation/causal-lm-pretraining`)

**Engineering Lineage:** Modern open-weights LLMs (Llama, Qwen, Mistral, Gemma) evolved steadily from the original 2017 Transformer by swapping post-norm LayerNorm + absolute positions + ReLU for **pre-norm RMSNorm**, **Rotary Position Embeddings (RoPE)** for relative position generalization, and gated **SwiGLU** MLPs. Hoffmann et al. (**Chinchilla**, 2022) reshaped pretraining budgets by showing earlier LLMs were severely undertrained relative to parameter count ($D \approx 20N$ compute-optimal), kicking off today's inference-optimal era of training smaller models on trillions of curated tokens.

- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) — Original scaled dot-product multi-head attention and Transformer architecture.
- [RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864) — Derives RoPE's complex-plane rotation property so attention dot products depend strictly on relative distance $m - n$.
- [GLU Variants Improve Transformer / SwiGLU (Shazeer, 2020)](https://arxiv.org/abs/2002.05202) — Empirical justification for replacing 2-matrix ReLU/GELU FFNs with 3-matrix gated SwiGLU blocks.
- [Training Compute-Optimal Large Language Models / Chinchilla (Hoffmann et al., 2022)](https://arxiv.org/abs/2203.15556) — Foundational scaling laws governing parameter count $N$ vs. training tokens $D$.
- [`nanoGPT` (Andrej Karpathy)](https://github.com/karpathy/nanoGPT) — Classic minimal PyTorch pretraining reference that inspired glass-box, framework-free LM education.
