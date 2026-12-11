# Qwen4 on Two DGX Sparks

Guide for the two additive recipes added for Qwen4 on a two-Spark cluster:

- `recipes/qwen4-35b-a3b-nvfp4-cluster.yaml` — default, serving the checkpoint this
  repository already supports through `mods/qwen4`.
- `recipes/qwen4-35b-a3b-hybrid-cluster.yaml` — the measured Pareto pick
  (NVFP4 experts + FP8 dense), marked experimental.

Contents: [§0 handoff and resume state](#0-handoff-state-of-this-checkout-and-how-to-resume)
· [§1 model selection](#1-fastest-model-with-the-least-loss-against-bf16) ·
[§2 two-Spark split](#2-two-sparks-how-to-split) · [§3 the recipes](#3-the-recipes) ·
[§4 optimization ladder](#4-optimization-ladder) ·
[§5 gated experiments](#5-gated-experiments) ·
[§6 verification protocol](#6-verification-protocol) ·
[§7 pending authority items](#changes-that-need-your-authority) ·
[§8 unknowns](#8-unknowns-only-your-hardware-can-settle) ·
[§9 baseline recipe diff](#9-baseline-comparison-what-changed-from-the-single-spark-qwen4-recipe) ·
[§10 review log](#10-review-log-what-was-inspected-to-produce-this) ·
[§11 decision records](#11-decision-records) ·
[§12 verification record](#12-verification-record) ·
[§13 work plan](#13-resuming-on-a-dgx-spark-ordered-work-plan) ·
[§14 results log](#14-results-log-template) · [§15 sources](#15-sources)

This document is written to be **self-contained for a fresh agent on a real DGX
Spark**. Everything needed to continue this work — what was reviewed, how each
decision was made, what changed relative to the single-Spark baseline recipe, what
was verified here versus what was only measured by other people, and the ordered
on-hardware plan with accept/reject criteria — is in here. Do not trust a number in a
table until it has been replaced by a local measurement in
[§12](#12-verification-record) / [§14](#14-results-log-template).

Scope of the change set: two new recipes, this guide, one new test file, and
**opt-in additive edits** to nine existing files (`launch-cluster.sh`,
`run-recipe.py`, `README.md`, `recipes/README.md`, `docs/AGENT_RUNBOOK.md`,
`docs/AGENT_DEVELOPMENT.md`, `tests/expected_commands.sh`, `tests/test_recipes.sh`,
`.github/workflows/test-recipes.yml`). Every existing-file edit is additive (194
insertions, 0 deletions) and gated behind a default-off flag or new data, so every
pre-existing recipe generates the identical command it generated before. Open
proposals still needing a decision are in
[Changes that need your authority](#changes-that-need-your-authority).

Constraint honoured throughout: no new container image. Everything runs on the two
images this repository already ships — `vllm-node` (`eugr/spark-vllm:latest`) and
`vllm-node-b12x` (`eugr/spark-vllm-b12x:latest`), the only images the scripts ever
pull (`build-and-copy.sh:10-11`). For Qwen4 specifically only `vllm-node` is viable;
see [§3](#3-the-recipes).

---

## 0. Handoff: state of this checkout and how to resume

### 0.1 Where the work stands

| Item | Value |
| --- | --- |
| Branch | `Qwen-4-multi` (git ref names cannot contain spaces; the requested `Qwen 4 multi` is invalid per `git check-ref-format`) |
| Forked from | `main` at `5f9e530` (`Merge branch 'eugr:main' into main`) |
| Remote | `origin` → `git@github.com:wildlifelabs/spark-vllm-docker.git` |
| New files | `recipes/qwen4-35b-a3b-nvfp4-cluster.yaml`, `recipes/qwen4-35b-a3b-hybrid-cluster.yaml`, `docs/QWEN4_DUAL_SPARK.md`, `tests/test_qwen4_dual_recipes.sh` |
| Modified files | the nine listed above, additive only |
| Local cluster config | none — only `.env.example` exists, so no `.env` was created or altered |
| Anything run against hardware | **nothing** — no Docker pull, build, container start, model download, or launch was executed |

### 0.2 Environment this was authored in (and its limits)

The design work was done on **macOS 27.2 / darwin arm64 — not a DGX Spark**. Consequences
the next agent must internalise:

- No Docker, no CUDA, no GB10. Nothing about launch behaviour was executed; every
  launch-path statement comes from reading this repository's code or from an external
  published measurement. Hardware-bound numbers are labelled as such.
- Host `python3` is 3.13 **without PyYAML**. `./run-recipe.sh` responds by
  `pip install`-ing into the host interpreter, so on a workstation use a venv and call
  the Python entry point directly:
  `PYTHON=/path/to/venv/bin/python` and `"$PYTHON" run-recipe.py ...`. On a Spark,
  `./run-recipe.sh` is the correct entry point and this caution does not apply.
- `bc` exists (`/usr/bin/bc`), which `tests/test_recipes.sh` needs.
- Two suites fail on macOS for reasons unrelated to this change set, and they fail
  identically at `5f9e530` (see [§12](#12-verification-record)). On Ubuntu a Spark has
  GNU coreutils, so `tests/test_cluster_topology.py` should pass there; if it does not,
  the cause is `realpath -m` or a missing tool, not Qwen4.
- `run-recipe.py --config /dev/null` is accepted for offline previews;
  `launch-cluster.sh` **rejects** `/dev/null` (`Error: Config file not found`) and needs
  a real, possibly empty, file.

### 0.3 Claim labels used throughout

| Label | Meaning |
| --- | --- |
| **repo-verified** | read directly from this repository at `5f9e530`, cited as `file:line` |
| **measured-external** | published measurement on GB10/Spark hardware by a third party; not reproduced |
| **self-reported** | model-card figure the author did not pair against a control run |
| **inferred** | reasoning from the above; the next agent's first job is to measure it |
| **verified here** | a check this session actually ran (`bash -n`, dry-runs, tests, stubbed `docker`) |

### 0.4 Re-establishing context in one minute

```bash
git log --oneline -3 && git status --short
./tests/test_recipes.sh                      # expect 72 passed, 0 failed
./tests/test_qwen4_dual_recipes.sh           # expect 91 passed, 0 failed
./run-recipe.sh qwen4-35b-a3b-nvfp4-cluster --dry-run \
  --config /dev/null -n 10.0.0.1,10.0.0.2    # inspect the generated vllm serve line
```

If those three pass, the checkout is in the state this document describes and you can
start at [§13](#13-resuming-on-a-dgx-spark-ordered-work-plan).

---


## 1. Fastest model with the least loss against BF16

### Why decode speed is what it is on a Spark

The GB10 shares 128 GB of LPDDR5x between CPU and GPU at a nominal 273 GB/s, and
measured streaming on the box is closer to ~190 GB/s ([arXiv:2611.20289 §II-A](https://arxiv.org/html/2611.20289),
[THEORY.md of the tuned Spark recipe](https://github.com/aarsh21/Qwen4-35B-A3B-DGX-Spark)).
At small batch, decode time per token is therefore
`bytes_read_per_token / achievable_bandwidth`. That makes **active** parameters and
weight format the dominant levers, not total parameters — and it means a 4-bit
checkpoint buys throughput exactly where the bytes are read every token.

This repository contains no measured generation throughput for Qwen4 (or for
Qwen3.8, Gemma4, Nemotron 3.5 and several others); its own documented numbers are
~73 t/s for DeepSeek V4.1 Flash on 3–4 Sparks (`README.md:401`), ~40 t/s for
GLM-4.7-Flash-AWQ solo (`README.md:1589`), and 60 t/s for gpt-oss-120b on the
third, MXFP4 image (`README.md:1595`), which the no-new-image rule excludes. It also
contains **no** quant-versus-BF16 quality measurement anywhere. So the ranking below
is built from external, published measurements on the same silicon, and every claim
is labelled measured or inferred.

### Model class: MoE with ~3–4 B active parameters wins

Output tokens/s from [arXiv:2611.20289, Table III](https://arxiv.org/html/2611.20289)
(two ASUS GX10 / GB10, vLLM 0.29, NGC 26.09, 8 704-token context, prefix caching off,
3 launches per point). "1×" is a single Spark; "ITL" is median inter-token latency at
one concurrent request. Read this table as a **relative ranking of model classes on
one Spark**, not a ceiling: its vLLM predates Qwen4 and MTP, and current nightlies
measure 393–415 tok/s at 16 concurrent requests for the same model class.

| Checkpoint | Active params | Peak tok/s (1 Spark) | ITL at c=1 |
| --- | --- | ---: | ---: |
| Llama-3.1-8B NVFP4 (dense) | 8B | 390 | 26 ms |
| Gemma-4-26B-A4B NVFP4 (MoE) | 4B | 381 | 35 ms |
| Nemotron-3.5-Lightning-30B-A3B NVFP4 | 3B | 344 | 22 ms |
| Qwen3-Next-80B-A3B NVFP4 | 3B | 284 | 27 ms |
| **Qwen3.6-35B-A3B NVFP4** | 3B | 244 | **14 ms** |
| gpt-oss-120b MXFP4 | 5.1B | 186 | 28 ms |
| Qwen3.6-27B NVFP4 (dense) | 27B | 81 | 84 ms |
| Qwen3.6-27B BF16 (dense) | 27B | 64 | 229 ms |

Two readings, and they disagree: **aggregate throughput** favours the
sliding-window/short-state MoEs (Gemma4-26B-A4B, Nemotron-3.5-Lightning), while
**per-user speed** — what makes a model feel fast — favours the hybrid
Gated-DeltaNet + sparse-attention MoEs, where only 1 of every 4 layers keeps a KV
cache. Qwen4-35B-A3B is the same architecture family as Qwen3.6-35B-A3B with more
experts and a 20 B n-gram (engram) table, and it is the strongest model in the class:
[Hugging Face's release post](https://huggingface.co/blog/qwen4) reports it matching
or beating the much larger Qwen3.8-Flash-Next on eight frontier benchmarks.

Single-stream and aggregate decode of Qwen4-35B-A3B itself on a Spark:

| Source | Checkpoint | c=1 | c=8 / c=16 | Notes |
| --- | --- | ---: | ---: | --- |
| `Pilcothink` card | BF16 | 30.6–34.6 tok/s | — | DGX-Spark column |
| [smfworks](https://github.com/smfworks/qwen4-dgx-spark) | `Qwen/Qwen4-35B-A3B-FP8` | 34–47 tok/s | 57–67 at c=3 | official FP8, 131K context |
| `Pilcothink` card | INT4 AutoRound g128 | 53.2–54.7 tok/s | — | W4A16 |
| [aarsh21](https://github.com/aarsh21/Qwen4-35B-A3B-DGX-Spark) | `local-inference-lab/...-NVFP4` | 40.7 → **52.3** tok/s | 241 at c=8, 362 at c=16 | stock recipe → tuned; +29 % |
| `HisyamN` card (stock vLLM) | `HisyamN/...-NVFP4` v2 | **71.1–72.2** tok/s; code 83.7–87.9 | 266–280 at c=8, **393–415** at c=16 | cold prefill 6.6–7.0k tok/s |
| [NVIDIA forum](https://forums.developer.nvidia.com/t/391329) | `ChironCourseworks/...-GB10Hybrid` | 86.1 tok/s (code) | 311 at c=12 (prose) | NVFP4 experts + FP8 dense |
| [MhaWay](https://github.com/MhaWay/Qwen4-Hybrid-Spark) | `RadixArk/...-NVFP4` + DFlash2 | 97.8 tok/s (coding) | 253 at c=8 | DFlash2 taps, NVFP4 KV |

Cross-source numbers are not directly comparable (different prompts, thinking modes,
context lengths); each row is internally consistent, and the ordering within each
source is what matters. Model-card figures are self-reported by their authors and
none of them were reproduced here.

Two figures are **not** applicable to these images and should not be quoted from:
`cfkydev`'s 219/169/144/93 tok/s single-Spark and 280/254/201/143 dual-Spark ladder,
which was measured with **SGLang plus custom SM121 kernel packs**, not vLLM.

**Answer to (1):** `Qwen4-35B-A3B` — ~3 B active parameters, 256 routed experts,
hybrid Gated-DeltaNet + Qwen Sparse Attention, 1M context — is the fastest *quality*
model available on the two shipped images. It needs no new image: `vllm-node` plus
the repository's existing `mods/qwen4` supplies checkpoint registration, the native
chat encoder and the `qwen4` reasoning/tool parsers (`mods/qwen4/README.md:3-6`).

### Quantization: the quality-versus-speed Pareto point

**Provenance first.** Only two Qwen4 checkpoints are official and hosted by Qwen:
`Qwen/Qwen4-35B-A3B` (BF16) and `Qwen/Qwen4-35B-A3B-FP8`. There is no `nvidia/*` or
`Inferact/*` Qwen4 release (HF API `author=nvidia` + `search=Qwen4` returns empty),
unlike Qwen3.8-Flash-Next and GLM-5.3, whose FP4-Local QAD checkpoints NVIDIA hosts.
So every 4-bit Qwen4 checkpoint is community-quantized, and verifying one is your job:
prefer a card that publishes its quantization config, a coherence suite, and deltas
against the BF16 reference.

The strongest published methodology is the [GB10Hybrid build log](https://forums.developer.nvidia.com/t/391329)
(4 145 s five-benchmark suite per checkpoint, paired per-question bootstrap, BF16 run
twice). "Share of BF16" is the pooled GSM8K + MMLU-Pro + IFEval + MATH-500 score.

| Checkpoint | Weights | KL vs BF16 | Top-1 token changed | Pooled Δ vs BF16 (95 % CI) | Share of BF16 | Decode |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| BF16 (reference, run 2) | BF16 | ~0 | — | −0.56 (−1.52, +0.37) = noise floor | 100.0 % | slowest |
| `Qwen/Qwen4-35B-A3B-FP8` | FP8 | 0.134 | 7.7 % | −0.68 (−1.59, +0.24) | 99.2 % | 34–47 t/s |
| **Hybrid: NVFP4 experts + FP8 dense** | mixed | 0.180 | 10.1 % | −0.91 (−1.91, +0.10) | 98.7 % | 1.7–1.8× FP8 |

Wider but weaker evidence, self-reported on model cards (different harnesses, not
comparable to each other, each internally paired):

| Checkpoint | Format | Published Δ vs BF16 |
| --- | --- | --- |
| `vrfai` FP8 | FP8 128×128 | GSM8K −0.08, MMMU −1.22 ("within noise") |
| `RadixArk` NVFP4 | NVFP4 W4A4 g16, FP8 PLE, BF16 attention/MTP/vision | GSM8K −0.5, AIME 2025 Δ0.00, Terminal-Bench 2.1 66.57 avg@4 |
| `vrfai` NVFP4 | NVFP4 W4A4 | GSM8K +0.45, MMMU **−2.56** (p=0.08) |
| `MJPansa` NVFP4-QAD | NVFP4 W4A4 + MXFP8 W8A8 attention + FP8 KV/PLE | GPQA Diamond 85.35 = 98.2 % of BF16 86.9 |
| `Pilcothink` INT4 | AutoRound g128 W4A16 | GSM8K −0.30, BoolQ −0.45, HellaSwag −0.41, tool-eval +1 |
| `Mohammed-nabulsi` AWQ | AWQ g32 W4A16, agent-calibrated | HumanEval+ 86.0→89.0, LiveCodeBench 37.3→40.7, BFCL 79.5→85.0, IFEval strict 79.3→80.6 |
| `local-inference-lab/...-NVFP4` (this repo's pinned checkpoint) | NVFP4 experts + NVFP4 PLE, MXFP8 attention, QAD | **none published** — the card says "may require further training" and reports only distillation-set loss |
| `IteraCompute` MXFP4 | MXFP4 W4A16 g32 | none downstream; weight SQNR 18.9 dB versus NVFP4's 20.5 dB |

Three readings:

1. The hybrid checkpoint's confidence interval **includes the BF16 run-to-run noise
   floor**, so on that suite it is not separable from the FP8 checkpoint while being
   roughly 1.7–1.8× faster, and on BFCL V4 multi-turn tool calling it scored *higher*
   than both BF16 runs (387/800 versus 368 and 373). Agentic tool use is the workload
   this model exists for.
2. **Where 4-bit does show real losses is not text accuracy.** Vision is the soft spot
   (MMMU −2.56 for one NVFP4 build while text moved ≤1 point), and the n-gram table is
   quantized to FP8 in every 4-bit build, which no text benchmark exercises.
3. **Quantization-aware distillation (QAD) helps measurably** — same W4A4 layout, QAD
   versus plain PTQ: KL 66.9e-3 → 61.2e-3, teacher-NLL 0.6305 → 0.6223 — but the
   checkpoint this repository pins is an explicit work-in-progress QAD artifact with no
   downstream evaluation published. Do not inherit NVIDIA's QAD quality claims
   (`README.md:365-376`) as evidence for it; gate it yourself.

Two costs of 4-bit that accuracy benchmarks do not see, taken from
[NVIDIA Model-Optimizer's Qwen3.6-35B-A3B study](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/megatron_bridge/tutorials/Qwen3.6-35B-A3B/README.md)
(same architecture family, GB200):

- **Abstention and hallucination degrade before accuracy does.** AA-Omniscience
  index: BF16 −11.3 → W4A16 NVFP4 −15.4 → W4A4 −19.1 → +QAD −27.5; hallucination
  rate 40.9 % → 45.8 % → 49.2 % → 61.4 %, at an unchanged ~21 % correct rate.
- **4-bit weights lengthen outputs.** SciCode completions grew 22.9 % under W4A16 at
  a fixed score, which is a direct serving-cost tax the throughput tables hide.
  `presence_penalty: 1.5` in non-thinking mode is the documented mitigation, and it
  is also Qwen's own recommendation for Qwen4 with thinking off.

Also note the format trap: **weight-only NVFP4 (W4A16) can be slower than BF16**,
because a BF16 activation forces the Marlin dequant path and never reaches the
Blackwell FP4 tensor cores — Model-Optimizer measured W4A16 below BF16 in 10 of 12
shapes while W4A4 beat BF16 in 9 of 12. This is why the repository's own
`qwen3.8-flash-next` recipes pair NVFP4 weights with FP4/FP8 activation policy knobs
(`B12X_W4A16_A4_PREFILL`, `VLLM_B12X_MOE_FP4_FORCE_A16`) rather than trusting the
weight format alone.

### Verdict

| Priority | Checkpoint | Format | Measured on Spark | Why |
| --- | --- | --- | --- | --- |
| **Fastest with BF16-equal quality** (the answer to "which model") | `HisyamN/Qwen4-35B-A3B-NVFP4` v2 | NVFP4 W4A4 experts + MXFP8 attention/shared/MTP + FP8 n-gram | 71.1–72.2 t/s c=1, 407–415 at c=16, code 83.7–87.9, cold prefill 6.6–7.0k — **stock vLLM** | Only checkpoint whose Spark numbers came from stock vLLM with flags this repository can already express; perplexity parity with the QAD baseline (code 1.7820 vs 1.7820) |
| **Best published quality statistics** | `ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid` | NVFP4 experts + FP8 dense/GDN/QSA/shared, BF16 embeddings/router/MTP | 86.1 t/s code, 311 at c=12 | Paired bootstrap versus BF16, interval inside the noise floor; best BFCL V4 score measured |
| **Lowest quality risk** | `Qwen/Qwen4-35B-A3B-FP8` (official) | FP8 experts, FP8 n-gram | 34–47 t/s c=1 | Lowest KL (0.134), smallest pooled delta, upstream-verified on GB10 — at ~2× the decode time |
| **Repo-supported path, smallest footprint** | `local-inference-lab/Qwen4-35B-A3B-NVFP4` | NVFP4 experts + NVFP4 n-gram, MXFP8 attention (QAD, WIP) | 40.7 → 52.3 t/s tuned | What `mods/qwen4` was verified against; 31.95 GiB on disk. **Publishes no downstream quality numbers — gate it** |
| Reference only | `Qwen/Qwen4-35B-A3B` (BF16) | BF16 | 30.6–34.6 t/s | The control you measure quality against; 105.87 GiB on disk |

### Switching the checkpoint

The two shipped recipes bake the id into `model:` and the `vllm serve` argument
(neither is templated), so serving a different checkpoint is a two-field local edit,
not a new file:

```bash
r=recipes/qwen4-35b-a3b-nvfp4-cluster.yaml
sed -i.bak 's|local-inference-lab/Qwen4-35B-A3B-NVFP4|HisyamN/Qwen4-35B-A3B-NVFP4|g' "$r"
./run-recipe.sh qwen4-35b-a3b-nvfp4-cluster --config /dev/null -n 10.0.0.1,10.0.0.2 --dry-run
```

Then re-run `./tests/test_qwen4_dual_recipes.sh` with the model name updated, and treat
the new checkpoint as untrusted until the quality gate in
[§6](#6-verification-protocol) passes. `HisyamN`'s card also uses
`--quantization modelopt_mixed` and a GPU-resident n-gram table; both are A/B items in
[Tier 2](#tier-2--measure-before-adopting-one-at-a-time).

The repository's standing warning applies to all of them: *"NVFP4 models on Spark are
not fully supported on vLLM (any build) yet... you will likely see Flashinfer errors
during load"* (`README.md:1500`). Budget for the gated experiments in
[§5](#5-gated-experiments) before trusting a run.

---

## 2. Two Sparks: how to split

### What the measurements say

[arXiv:2611.20289](https://arxiv.org/html/2611.20289) benchmarked 17 checkpoints on
two GB10 boxes cabled directly over ConnectX-7 (4 RoCEv2 rails), vLLM with NCCL 2.31.2,
concurrency 1–64, three launches per point, 846 windows:

| Strategy | Peak throughput vs 1 Spark | ITL at c=1 vs 1 Spark | Verdict |
| --- | --- | --- | --- |
| **TP=2** | median **1.59×** (1.36–1.68×) | **0.52–0.73×** (MoE 0.60–0.73×) | Highest peak and highest goodput under a 100 ms ITL objective; higher than PP=2 in 93 of 96 matched comparisons, never lower |
| PP=2 | median 1.39× | 0.99–1.03× (no gain) | Only wins on multi-chunk prefill; 0.74–1.02× of TP=2's peak |
| Two independent replicas (DP) | ~2× at high concurrency | 1.0× | Beats TP=2 on pure throughput at high concurrency; cannot meet a strict latency SLO |
| 1 Spark | 1.0× | 1.0× | Lowest GPU energy per token at matched concurrency |

Two findings shape these recipes:

- For a model that **fits on one Spark** — Qwen4 does, at 21–37 GiB of GPU-resident
  weights — TP=2 is the right default for interactive/low-concurrency serving, and
  **two solo replicas is the better choice for high aggregate throughput**.
- **Dropping weight precision buys more single-user speed than adding a second Spark
  does.** NVFP4 beat the second-Spark gain at BF16 across the precision ladders. Fix
  the format before adding hardware.

### Why TP=2 is expensive here, and what the recipe does about it

Spark has **no GPUDirect RDMA**: NCCL stages every transfer through host-registered
buffers in the same LPDDR5x the GPU is reading weights from, and microbenchmarks put
a 1–8 MiB all-reduce at **593–658 µs**. A 40-layer model under TP=2 issues roughly
80 collectives per decode step. Qwen4's hidden size is 2048, so the payload is tiny
(~4 KiB per token per all-reduce) and the cost is latency, not bandwidth — which is
exactly the regime where vLLM's own RoCE allreduce path, rather than NCCL, should
serve the request. That path is already the repository's practice on dual-Spark
recipes (`recipes/qwen3.8-flash-next-nvfp4-cluster.yaml` sets
`VLLM_ENABLE_ROCE_ALLREDUCE=1`, `VLLM_ROCE_ALLREDUCE_MAX_SIZE=2MB`, `NCCL_BUFFSIZE`,
`NCCL_MAX_CTAS=8`), and the new recipes inherit those four variables.

### What the tooling does for a two-node run

- `run-recipe.py` resolves nodes in the order `-n` → `.env CLUSTER_NODES` →
  `autodiscover.sh`, treats `len(nodes) > 1` as cluster mode, and passes
  `-t <container> -n <list>` plus one `-e` per recipe `env:` entry
  (`run-recipe.py:1091-1190`, `:1532-1537`). Recipe `env:` values are appended
  **last**, so they win over launcher defaults.
- `launch-cluster.sh` defaults to the **no-Ray native path** (`:45`) and injects
  `--nnodes/--node-rank/--master-addr/--master-port` per node, adding `--headless`
  for rank ≥ 1 (`:1290-1303`, `:1771-1812`). Never write those flags in a recipe.
- Node count is checked against the command: `required_nodes = tp * pp * dp`
  (`launch-cluster.sh:1826-1848`); extra configured peers are silently trimmed, so
  a TP=2 recipe on a three-Spark `CLUSTER_NODES` uses the first two.
- Mods are applied to the head **and** every worker (`launch-cluster.sh:1613-1622`),
  so `mods/qwen4` lands on both Sparks.
- A two-node graph never enters the ring code path (`cluster_topology.py:79-85` needs
  ≥4 nodes), so no ring NCCL pins are required.

### Networking prerequisites

`docs/NETWORKING.md` covers cabling and passwordless SSH. Two hazards specific to a
two-Spark pair:

1. **Autodiscovery misreads a two-node pair.** It accepts only 2 or 4 Up ConnectX-7
   ports and interprets two cables between two Sparks as a 3-node mesh
   (`autodiscover.sh:104-231`). Passing **both** `--eth-if` and `--ib-if`
   short-circuits detection entirely (`autodiscover.sh:98-101`).
2. **NCCL silently falls back to TCP** when the RDMA devices are not visible in the
   container — the failure is a slow run, not an error. Verify with
   `--nccl-debug INFO` and look for `NET/IB` on all rails, and validate the links
   out of band with the `ib_write_bw` command in `docs/NETWORKING.md:606-645`.

---

## 3. The recipes

```bash
# Validate without touching anything (synthetic node list, no .env, no Docker):
./run-recipe.sh qwen4-35b-a3b-nvfp4-cluster --config /dev/null -n 10.0.0.1,10.0.0.2 --dry-run

# First real run: pulls vllm-node, downloads the model, distributes both:
./run-recipe.sh qwen4-35b-a3b-nvfp4-cluster --setup --earlyoom

# Steady state:
./run-recipe.sh qwen4-35b-a3b-nvfp4-cluster --earlyoom

# The Pareto pick, after you have validated it:
./run-recipe.sh qwen4-35b-a3b-hybrid-cluster --setup --earlyoom
```

`--earlyoom` is a launcher flag, not a recipe field (`recipes/README.md:289`); use it
on Spark's shared memory pool. Text-only workloads: append
`-- --language-model-only` to drop the vision encoder.

What each non-obvious part of the command buys:

| Setting | Why | Evidence |
| --- | --- | --- |
| `--tensor-parallel-size 2` | Halves per-node weight traffic per decode step | 0.52–0.73× ITL, 1.59× peak (arXiv:2611.20289) |
| `--tokenizer-mode/reasoning-parser/tool-call-parser qwen4`, `--enable-auto-tool-choice` | The four flags `mods/qwen4` exists to make work | `mods/qwen4/README.md`; `ModsPerfScout` mod requirement table |
| `--enable-prefix-caching`, `--enable-chunked-prefill`, `--trust-remote-code` | vLLM's base args for this model | [official recipe YAML](https://raw.githubusercontent.com/vllm-project/vllm/main/recipes/models/Qwen/Qwen4-35B-A3B.yaml) |
| `--max-num-batched-tokens 8192` | Without an NVML memory total vLLM silently uses a **2048**-token budget on GB10 | arXiv:2611.20289 §IV-B |
| `--speculative-config ... "num_speculative_tokens":2` | 2 drafts beat 3 on aggregate rate | forum MTP sweep (536 vs 461 t/s at 16 req); +6 % c=8 |
| `..."index_share_for_mtp_iteration":true` | Draft steps 2–3 replay as one CUDA graph instead of a CPU metadata rebuild | [vLLM day-0 blog](https://vllm-project.github.io/2026-12-04/qwen4-35b-a3b.html), PR #58449 |
| `..."draft_lm_head_quantization":"nvfp4"` | The drafter otherwise re-reads the BF16 248 K × 2048 lm_head every draft step (~40 % of a step's bytes) | +16 % c=1, +12–30 % c=8; BF16 draft head made MTP **slower** than plain decoding |
| `--engram-config '{"disk_offload": true}'` | Keeps the 20.5 GiB (FP8) / 38.2 GiB (BF16) n-gram table out of host RAM, which TP=2 would otherwise need twice | measured equal decode at 16 requests, 137 s start, 73 GiB host free |
| `--kv-cache-dtype fp8` (default) | NVFP4 KV needs QSA kernels for SM121 that the shipped wheels may not carry | see [§5](#5-gated-experiments) |
| `--attention-config.indexer_kv_dtype fp8` | vLLM's setting for the sparse-attention indexer cache | official recipe |
| `--no-enable-flashinfer-autotune` | Faster start; autotune is also implicated in multi-node startup deadlocks | official recipe; arXiv §IV-B |
| `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'` | Matches this repository's Qwen4 solo recipe | `recipes/qwen4-35b-nvfp4.yaml:31` |
| `--gpu-memory-utilization 0.75` / `0.7` | Unified memory must also hold the engine, host buffers and OS | vLLM's GB10 preset uses 0.75; this repo's dual recipe uses 0.7 |
| `VLLM_ENGINE_READY_TIMEOUT_S=1800` | First start after a download exceeds the 600 s ready timeout on Spark | official recipe troubleshooting |
| `VLLM_USE_RUST_FRONTEND=0` | The state `mods/qwen4` was verified against | `recipes/qwen4-35b-nvfp4.yaml:16-17` |

Deliberately **not** in the recipes:

- `--moe-backend b12x` — with an unquantized MTP MoE layer, vLLM aborts engine
  startup: `ValueError: moe_backend='b12x' is not supported for unquantized MoE`
  ([vllm-project/vllm#72239](https://github.com/vllm-project/vllm/issues/72239),
  reported on this very checkpoint). Removing it falls back to
  `FlashInferExperts [w=nvfp4, a=nvfp4]` for the 40 trunk layers, which passed
  1–64 concurrency benchmarks.
- `container: vllm-node-b12x` — the B12X lane builds vLLM from
  `local-inference-lab/vllm@dev/karmic-kraken` (`build-and-copy.sh:36-43`), whose model
  registry registers only `Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration` and
  `Qwen4ExpMTP` — the Qwen3.8-Flash-Next architecture. `Qwen4MoeForConditionalGeneration`
  with `model_type: qwen4_moe` is absent, so the checkpoint will not resolve, and the
  fork-only knobs those recipes use (`--load-format b12x`, `--gdn-decode-kernel b12x`,
  `ple_table_memory`) do not exist upstream. **Qwen4 is a regular-image-only model in
  this repository.**
- B12X *kernels* are still reachable from `vllm-node`, because the regular build compiles
  FlashInfer from source and applies the b12x patches (`Dockerfile:124`, `:558-667`,
  `:879`). See Tier 2 for the measured tradeoff — it costs you MTP.
- `--load-format instanttensor` — the solo recipe uses it, but on two nodes with a
  disk-offloaded engram table it is an avoidable second variable. Try it in [§5](#5-gated-experiments).
- Orchestration flags (`--nnodes`, `--node-rank`, `--master-addr`, `--headless`,
  `--distributed-executor-backend`) — owned by the launcher.

---

## 4. Optimization ladder

Apply one change at a time, with a control run on both sides. "Effect" is a
published measurement, not a projection.

### Tier 1 — already in the recipes

| # | Change | Measured effect | Risk |
| --- | --- | --- | --- |
| 1 | Quantized draft head (`draft_lm_head_quantization: nvfp4`) | +16 % c=1, +12–30 % c=8; without it MTP can be slower than no speculation at all | low |
| 2 | `index_share_for_mtp_iteration: true` | removes a CPU metadata rebuild between draft steps | low |
| 3 | 2 speculative tokens, not 3 | 536 vs 461 tok/s at 16 requests | low |
| 4 | Explicit `--max-num-batched-tokens 8192` | lifts the silent 2048-token GB10 chunk budget | low |
| 5 | Prefix caching + chunked prefill | cached prefixes skip prefill (agents resend system prompts) | low |
| 6 | Engram table on local NVMe (`disk_offload`) | equal decode, fastest start, ~73 GiB host RAM free | needs local NVMe, not NFS |
| 7 | RoCE allreduce + NCCL tuning env | targets the 593–658 µs/collective TP=2 tax | low |
| 8 | TP=2 (topology) | 1.59× peak, 0.60–0.73× ITL for MoE | needs verified RoCE |
| 9 | FlashInfer autotune off | faster, deterministic start | small prefill cost |
| 10 | CUDA graphs `FULL_AND_PIECEWISE` | repo-verified combination for this arch | low |

### Tier 2 — measure before adopting (one at a time)

| # | Change | Expected | How to check | Risks |
| --- | --- | --- | --- | --- |
| 11 | Turn FlashInfer autotune back **on** (drop `--no-enable-flashinfer-autotune`, or `--kernel-config '{"enable_flashinfer_autotune": true}'`) | **+47 % at c=1** (175.0 → 256.8 tok/s) | A/B the same prompt set after warmup | longer start; autotune is implicated in multi-node startup deadlocks, so prove it on one Spark `--solo` before enabling it on the pair |
| 12 | `--kv-cache-dtype nvfp4` | 1.6–1.8× KV pool (measured 434 K → 1.08 M tokens), prefill −3 %, decode flat | [§5 probe](#5-gated-experiments) | kernels may be missing on SM121; experimental, unvalidated numerics |
| 13 | Pin every container to the fast CPU cores: `./run-recipe.sh RECIPE --cpuset-cpus "5-9,15-19"` (or `cpuset_cpus:` in the recipe, or `VLLM_SPARK_CPUSET_CPUS`) | +10–28 % c=1; 3 B active params leaves the engine thread CPU-bound | confirm topology with `lscpu -e`, then A/B tok/s with and without | fast-core IDs are firmware-specific; pinning the wrong cores is worse than no pinning |
| 14 | n-gram (engram/PLE) table placement | GPU-resident measured **+4 %**; `disk_offload` **−1.9 %** at c=1 and **−6.7 %** at c=32 in one build; host RAM is the reference | compare all three with `mods/memory-profile` host check | GPU-resident costs ~20 GiB of the shared pool; disk needs local NVMe |
| 15 | `--max-num-seqs 32` | 362 tok/s was measured at 16 with a 72 GiB budget; only helps if the KV pool supports it | read the reported KV token capacity at startup | OOM / preemption on shared memory |
| 16 | `--language-model-only` | frees the 0.83 GiB vision tower for KV; avoids the R595-driver PTX issue | `/v1/chat/completions` with an image must be dropped | no vision; MMMU is the least-verified area under 4-bit |
| 17 | `--moe-backend b12x` **with speculation disabled** | best published prefill (26 835 tok/s batched 8×8K, +14.9 %) and largest KV pool (5.92 M tokens) | prefill-heavy benchmark, plus a coherence suite | mutually exclusive with MTP ([#72239](https://github.com/vllm-project/vllm/issues/72239)); **never `--moe-backend flashinfer_b12x`** — it failed 5/5 coherence checks in that study |
| 18 | `--quantization modelopt_mixed` explicitly | pins the mixed NVFP4/MXFP8/FP8 layout instead of trusting auto-detection | diff the load log's quantization lines | `VLLM_CSF_RESIDENT=1` is load-time only and must not linger in the serving environment (`README.md:2010-2028`) |
| 19 | `--load-format instanttensor` | faster load; the repo calls the b12x loader faster still, but that is the other image | compare start-to-ready time | extra variable with disk offload |
| 20 | `--ray` (runner flag) instead of the default no-Ray native path | the published two-GB10 study coordinated multi-node with Ray 2.56.1 | A/B decode, TTFT and goodput | the repository's own guidance is that no-Ray is faster to start |
| 21 | `PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.8` | caps reservation during A16 weight preparation on shared RAM | `mods/memory-profile` capacity check | caps serving too; independent of `--gpu-mem` (`recipes/README.md:328-336`) |
| 22 | `mods/drop-caches` | unblocks loads near the memory ceiling (`README.md:966`) | watch load time | extra cron in-container |
| 23 | `mods/memory-profile` | real sizing data instead of guessing `--gpu-mem` | its `capacity.py --check-host` | needs `-v <dir>:/memory-profiles`, same run id per node |
| 24 | `VLLM_USE_RUST_FRONTEND=1` | vLLM's recommended frontend for Qwen4 | A/B the same benchmark | untested with `mods/qwen4`, which registers engine-side adapters |
| 25 | DFlash2 draft (`RadixArk/Qwen4-35B-A3B-Dflash2`) | 97.8 vs 72.6 tok/s coding in one source's harness | needs a licensed, hash-verified taps patch | do **not** combine with `draft_lm_head_quantization: fp8` — that path can trim the target vocabulary |
| 26 | `--enable-expert-parallel` | shards 256 experts across the two nodes | A/B decode + TTFT | b12x MoE rejects EP outright; all-to-all over RoCE at decode latency is likely net-negative |

### Tier 3 — host hygiene, no code

From this repository's own operational notes: run without a graphical session
(`README.md:1116`), keep swap enabled (`README.md:762`), keep firmware/CPU clock
settings current (`README.md:1129`), put the checkpoint on local NVMe, and use
`--earlyoom` (defaults `-M 524288,1048576`-style absolute thresholds,
`README.md:2266-2272`). Validate the interconnect with the `ib_write_bw` recipe in
`docs/NETWORKING.md:606-645`.

### Rejected on evidence

- **PP=2**: no unloaded-latency gain (0.99–1.03×), 0.74–1.02× of TP=2's peak. Only
  worth revisiting for prompts spanning multiple prefill chunks.
- **Two solo replicas as the default**: correct for high aggregate throughput, but
  cannot meet a strict per-user latency objective, and the launcher has no built-in
  load balancer across solo instances. Use it deliberately: run the recipe `--solo`
  on each Spark and balance externally.
- **A second Spark with a BF16 checkpoint**: strictly worse than the same single
  Spark at NVFP4.

---

## 5. Gated experiments

The single open question that changes the throughput picture is whether this image
can serve Qwen4's **native NVFP4 KV cache** on SM121. The model is trained for it
(3.6× smaller than BF16; ~8 GiB per 1M-token context), and vLLM's own DGX Spark preset
moved to a nightly image for exactly that reason. Three upstream changes are involved:
[PR #59791](https://github.com/vllm-project/vllm/pull/59791) (NVFP4 KV on SM120/121 via
FlashInfer), [PR #64199](https://github.com/vllm-project/vllm/pull/64199) (NVFP4 main KV
for QSA, merged), [PR #72087](https://github.com/vllm-project/vllm/pull/72087) (Triton
fallback for QSA NVFP4 on SM11x–12x). Two field reports on the stock image failed with
`QSA NVFP4 on SM12x requires cake_qsa_nvfp4 kernel sources`, because the PyPI FlashInfer
wheel strips experimental kernel sources and CAKE's arch table listed 12.0 but not 12.1.
This repository's image builds FlashInfer **from source** (`Dockerfile:124`,
`build-and-copy.sh:47`), so the sources are present and the outcome is genuinely unknown —
probe it rather than assume.

```mermaid
flowchart TD
    A[dry-run recipe with 2 synthetic nodes] --> B{command looks right}
    B -->|no| Z[fix recipe]
    B -->|yes| C[probe image capabilities<br/>vllm serve --help grep]
    C --> D[launch with kv_cache_dtype fp8]
    D --> E{healthy and KV tokens reported}
    E -->|no| Y[drop unsupported flags<br/>per the fallback table]
    Y --> D
    E -->|yes| F[baseline llama-benchy run]
    F --> G{nvfp4 KV probe passed}
    G -->|yes| H[A/B kv_cache_dtype nvfp4<br/>keep if KV pool up and decode not down]
    G -->|no| I[keep fp8 and log the probe failure]
    H --> J[Tier 2 ladder, one change per run]
    I --> J
```

Probe without launching a model:

```bash
IMAGE=vllm-node
docker run --rm --gpus all "$IMAGE" vllm serve --help 2>&1 | \
  grep -E 'kv-cache-dtype|engram-config|attention-config|language-model-only|max-num-batched-tokens'
docker run --rm --gpus all "$IMAGE" python3 -c 'import vllm; print(vllm.__version__)'
docker run --rm --gpus all "$IMAGE" python3 -c \
  'from vllm.config import CacheConfig; import typing, dataclasses; print([f.name for f in dataclasses.fields(CacheConfig)])'
```

Fallback table — if the first launch fails, remove the flagged item and retry,
recording which one it was:

| Symptom | First fix |
| --- | --- |
| `unrecognized arguments: --engram-config` | delete `--engram-config ...`; accept the host-RAM n-gram table (needs ~20 GiB free per node) |
| `unrecognized arguments: --attention-config.indexer_kv_dtype` | delete that flag |
| `--kv-cache-dtype nvfp4` rejected or CUDA error | keep `fp8`; report the probe output |
| `moe_backend='b12x' is not supported for unquantized MoE` | you added `--moe-backend b12x`; remove it ([#72239](https://github.com/vllm-project/vllm/issues/72239)) |
| `engine input registration timed out after 600s` | already covered by `VLLM_ENGINE_READY_TIMEOUT_S=1800`; also flush the page cache before the first start |
| vision encoder `PTX compiled with an unsupported toolchain` | upgrade to an R595+ driver or run `-- --language-model-only` |
| worker rank exits, Gloo peer disconnect | lower `--gpu-memory-utilization`; a too-high budget fails the worker's free-memory check before weights load (`recipes/README.md:341-345`) |
| NCCL on TCP, not `NET/IB` | pass `--eth-if` and `--ib-if` explicitly; re-run with `--nccl-debug INFO` |

---

## 6. Verification protocol

The repository prescribes `llama-benchy` (`README.md:2655-2657`) and nothing else, so
benchmarking is otherwise undefined. Use a fixed protocol so runs are comparable, and
reuse the methodology the repository's own mod studies used (three runs, `pp=2048`,
`tg=256`, 8K/16K/32K depths, coherence checks — `mods/fix-eagle-fine-prefix/README.md:84-113`):

1. `--dry-run` both recipes with `--config /dev/null -n 10.0.0.1,10.0.0.2` and check
   the generated command. `./tests/test_qwen4_dual_recipes.sh` asserts the important
   flags and the forbidden ones.
2. Launch, then confirm the engine's own numbers before benchmarking: KV pool in
   tokens, GPU-resident weights, and `NET/IB` on all rails in the NCCL log.
3. Warm the server: the first several long prefills run at about half speed until the
   kernels are hot. Discard them.
4. Measure c=1 and c=8, prose **and** code prompts, thinking on **and** off. Draft
   acceptance swings from 50 % to 99 % with the text type, so a single prompt style
   misleads.
5. Keep the speculative-decode counters (`accepted/draft tokens`); a throughput gain
   with collapsing acceptance means the config is wrong, not better.
6. Record for every kept change: command line, image id (`docker image inspect`),
   checkpoint revision, KV tokens, tok/s, TTFT, acceptance, `MemAvailable` floor.
7. Quality gate before promoting any quantization or KV change: a GSM8K + MMLU-Pro +
   IFEval + MATH-500 subset plus a tool-calling set, paired per question, compared
   against your BF16 or FP8 baseline. The published deltas you are trying to stay
   inside are ±1 point with a confidence interval that crosses zero.

---

## 7. Changes that need your authority

A1-A3 and A6 are **implemented** in this checkout, each opt-in or additive so every
existing recipe generates the identical command it generated before. A4 and A5 remain
proposals: A4 needs a real image to test against, and A5 patches numerics-affecting
kernels that cannot be validated without a Spark.

**A1 — implemented: CPU pinning.** `--cpuset-cpus 5-9,15-19` on the GB10's
Cortex-X925 cores measured **+10–28 % single-stream**, because 3 B active parameters
leave the engine thread CPU-bound. Implemented as an opt-in flag, three ways, with the
command line taking precedence:

```bash
./run-recipe.sh qwen4-35b-a3b-nvfp4-cluster --cpuset-cpus "5-9,15-19"   # per run
# or cpuset_cpus: "5-9,15-19"                                           # in the recipe
# or VLLM_SPARK_CPUSET_CPUS="5-9,15-19"                                 # host default
```

`launch-cluster.sh` parses `--cpuset-cpus` and `--cpuset-cpus=`, validates the list,
and appends `--cpuset-cpus` to the shared container arguments, so the head and every
worker are pinned identically. Nothing is passed when unset, which keeps every existing
launch byte-identical; `NCCL_IGNORE_CPU_AFFINITY=1` still covers NCCL's own threads.
Covered by `test_launch_cmd_cpuset_passthrough` in `tests/test_recipes.sh` and by
`tests/test_qwen4_dual_recipes.sh`. Confirm your topology with `lscpu -e` first: the
fast-core IDs are firmware-specific, and pinning the wrong cores is worse than nothing.

**A2 — implemented: documentation.** `README.md` gained a dated CHANGELOG entry and a
pointer from the dual-Spark quick start; `recipes/README.md` gained a
"Qwen4 on Two DGX Sparks" section, the `cpuset_cpus` recipe field, and the
`--cpuset-cpus` CLI entry.

**A3 — implemented: repository test wiring.** `tests/expected_commands.sh` gained
`QWEN4_NVFP4_CLUSTER_TP/ARGS` and `QWEN4_HYBRID_CLUSTER_TP/ARGS`, and `main()` in
`tests/test_recipes.sh` now calls `verify_cluster_args` for both recipes.
`tests/test_qwen4_dual_recipes.sh` stays as the guardrail test for the things
`verify_cluster_args` cannot express (forbidden flags, speculative-config contents,
`cluster_only` enforcement, checkpoint/model consistency).

**A4 — `mods/qwen4` re-verification:** its README claims verification against vLLM
revision `df2accab4`; the regular lane builds `main` (`Dockerfile:307-308`). If a
launch fails inside the patched files, the mod needs refreshing — a change to an
existing mod.

**A5 — new `mods/qwen4-sm121-nvfp4-kv` (additive, but not shipped here):** a mod that
maps compute capability `(12, 1)` onto the CAKE NVFP4 QSA kernel set so
`--kv-cache-dtype nvfp4` works on GB10. Two independent community projects have each
done this by patching FlashInfer's `ARCH_BY_CAPABILITY`, the decode thread/CTA tables
and the `build.json` manifest ([aarsh21's build.sh](https://github.com/aarsh21/Qwen4-35B-A3B-DGX-Spark),
[MhaWay's patches/patch_sm121.py](https://github.com/MhaWay/Qwen4-Hybrid-Spark)). I did
not write it blind: it must be derived from the exact FlashInfer tree inside your
`vllm-node` image, and it patches numerics-affecting kernels, so it needs your go-ahead
and a validation pass (needle-in-a-haystack at several depths, plus the quality gate in
[§6](#6-verification-protocol)) before it earns a place in `mods/`.

**A6 — implemented: agent documentation.** `docs/AGENT_RUNBOOK.md` §3 gained the
two-Spark autodiscovery misread and the `ib_write_bw` / NCCL-TCP-fallback check, §4
gained the synthetic two-node dry-run for cluster-only recipes with the assertions it
must satisfy, and `docs/AGENT_DEVELOPMENT.md` lists
`./tests/test_qwen4_dual_recipes.sh` in the CI-equivalent command block.
`.github/workflows/test-recipes.yml` chmods and runs the new test.

---

## 8. Unknowns only your hardware can settle

1. Whether `eugr/spark-vllm:latest` as pulled today carries QSA NVFP4 KV for SM121, or
   needs A5. Decide with the [§5](#5-gated-experiments) probe.
2. Actual GPU-resident weight footprint and KV token capacity for each checkpoint on
   your boxes (published figures come from other builds and other owners' boxes).
3. `mods/qwen4` compatibility with the hybrid checkpoint's tokenizer assets — if the
   native encoder is rejected, use `--tokenizer-mode hf` plus the checkpoint's
   `tokenizer-compat/` folder, as its card prescribes.
4. Whether RoCE allreduce is actually engaged for Qwen4's hidden size of 2048 (payload
   ~4 KiB/token) rather than falling through to NCCL: confirm in the log, and A/B
   `VLLM_ENABLE_ROCE_ALLREDUCE=0`.
5. Draft acceptance on your prompt mix; every published acceptance figure is
   workload-specific (50–99 %).
6. Whether the CUDA-graph mode should be `FULL_AND_PIECEWISE` or `FULL_DECODE_ONLY` for
   a two-node decode-heavy load: A/B them.
7. Your GB10 core layout before pinning (`lscpu -e`), since the pinned core list is
   topology-specific.

---

## 9. Baseline comparison: what changed from the single-Spark Qwen4 recipe

The repository already shipped `recipes/qwen4-35b-nvfp4.yaml` (added 2026-12-04,
`README.md:361-365`). `recipes/qwen4-35b-a3b-nvfp4-cluster.yaml` is a deliberate
divergence from it, not a copy. Every difference, with the reason and the revert
condition:

| # | Setting | Baseline (solo) | This recipe (cluster) | Why it changed | Revert / A/B if |
| --- | --- | --- | --- | --- | --- |
| 1 | Mode | `solo_only: true` | `cluster_only: true` | two-node only; `--solo` is now refused by `run-recipe.py:1148` | if you want a one-Spark control, use the baseline recipe instead of editing this one |
| 2 | `tensor_parallel` | 1 | **2, and now explicit in `defaults:`** | cluster mode injects nothing (solo mode injects `tensor_parallel=1`), so a 2-node recipe that omits it would launch TP=1 and silently waste a Spark | none — required |
| 3 | `max_model_len` | `"auto"` | `262144` | a fixed context makes KV capacity and every benchmark comparable across runs; `auto` on a 1M-context model risks a huge reservation on shared memory | raise for long-context tests, but re-measure KV tokens when you do |
| 4 | `max_num_seqs` | 4 | 16 | aggregate throughput is what a pair is for; 16 is the concurrency at which the published MTP and scaling sweeps peaked | if KV tokens/report say the pool cannot hold 16×context, drop to 8 and record it |
| 5 | `max_num_batched_tokens` | 4096 | **8192** | vLLM falls back to a 2048-token chunk budget on GB10 because NVML reports no memory total; 4096 leaves prefill on the table | if prefill-heavy load shows queueing, A/B 4096/8192/16384 |
| 6 | `gpu_memory_utilization` | 0.8 | **0.75** (NVFP4) / **0.70** (hybrid) | upstream's GB10 preset for this model is 0.75; the hybrid checkpoint keeps more components in BF16, and the host needs room for the engine plus the n-gram table | if the worker dies in the free-memory check before weights load, lower it 0.05 at a time |
| 7 | Speculative config | `{"method":"mtp","num_speculative_tokens":3}` | `{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}` | 2 drafts beat 3 on aggregate rate (536 vs 461 tok/s at 16 requests); the quantized draft head is worth +16 % c=1 / +12–30 % c=8 and without it MTP can be *slower* than plain decoding; index sharing keeps draft steps in one CUDA graph | if single-user latency matters more than aggregate, A/B `num_speculative_tokens: 3` back |
| 8 | `--load-format instanttensor` | present | **removed** | with `disk_offload` on two nodes it is a second uncontrolled variable in the load path | Tier 2 row 19: A/B start-to-ready time with it re-added |
| 9 | `--enable-prefix-caching`, `--enable-chunked-prefill` | absent | **added** | upstream's base args for this model; agents resend system prompts, and chunked prefill keeps decode from stalling behind long prompts | none — but if a tool-calling bug appears, prove it by disabling one at a time |
| 10 | `--engram-config '{"disk_offload": true}'` | absent | **added** | under TP=2 the 20.5 GiB (FP8) n-gram table would otherwise be resident in host RAM on *both* Sparks of a 128 GB unified-memory box | Tier 2 row 14: compare host-RAM and GPU-resident placement for the ~2–7 % penalty |
| 11 | `--attention-config.indexer_kv_dtype fp8` | absent | **added** | vLLM's knob for the sparse-attention indexer cache, from the official Qwen4 recipe | if the flag is unrecognised, delete it (`--help` probe in [§5](#5-gated-experiments)) |
| 12 | `--no-enable-flashinfer-autotune` | absent | **added** | deterministic, faster start, and autotune is implicated in multi-node startup hangs | **Tier 2 row 11 is the single most promising revert: +47 % at c=1 with autotune on** |
| 13 | `env:` | `VLLM_USE_RUST_FRONTEND: "0"` only | same **plus** `VLLM_ENGINE_READY_TIMEOUT_S=1800`, `VLLM_ENABLE_ROCE_ALLREDUCE=1`, `VLLM_ROCE_ALLREDUCE_MAX_SIZE=2MB`, `NCCL_BUFFSIZE=1048576`, `NCCL_MAX_CTAS=8` | first start after a download exceeds the 600 s ready timeout; the last four are the dual-Spark cross-node allreduce path this repository already uses for `qwen3.8-flash-next-nvfp4-cluster` | A/B `VLLM_ENABLE_ROCE_ALLREDUCE=0` once and record which path the log shows |

Deliberately **identical** to the baseline, so a comparison between the two recipes
isolates the two-node changes: `model:` `local-inference-lab/Qwen4-35B-A3B-NVFP4`,
`container: vllm-node`, `mods: [mods/qwen4]`, `--trust-remote-code`,
`--tokenizer-mode/--reasoning-parser/--tool-call-parser qwen4`,
`--enable-auto-tool-choice`, `--kv-cache-dtype fp8`,
`--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'`,
`VLLM_USE_RUST_FRONTEND=0`, `host: 0.0.0.0`, `port: 8000`.

`recipes/qwen4-35b-a3b-hybrid-cluster.yaml` differs from the NVFP4 cluster recipe in
exactly two ways: `model:` / the served id, and `gpu_memory_utilization: 0.7`. If its
launch fails inside the tokenizer or renderer, the first thing to try is the
checkpoint's own compatibility folder:

```bash
./run-recipe.sh qwen4-35b-a3b-hybrid-cluster --earlyoom \
  -- --tokenizer-mode hf --tokenizer "ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid/tokenizer-compat"
```

Recipe-authoring traps that bit the design and will bite an editor
(`run-recipe.py:172-260`, `:1440-1600`):

- Only `command:` is `str.format`-templated. `model:`, `container:` and every `env:`
  value are **not**, and literal `{`/`}` inside `command` must be doubled — which is
  why the JSON flags read `'{{"disk_offload": true}}'`.
- Unknown top-level recipe keys are silently ignored, so a typo'd key fails open.
  `tests/test_qwen4_dual_recipes.sh` is what catches that class here.
- `defaults:` values reach the command line only through a `{placeholder}`; setting a
  default that `command` never references does nothing.

---

## 10. Review log: what was inspected to produce this

Everything below was read at `5f9e530`. Line numbers refer to that commit.

**Runner and launcher contract** — `run-recipe.py:172-260` (schema, `setdefault`
fields, version gate), `:1091-1190` (mode/mode-conflict/node resolution, the
`cluster_only`+`--solo` refusal at `:1148`), `:1440-1497` (dry-run launcher command
assembly), `:1532-1603` (real launcher command assembly), `list_recipes` (flat
`recipes/*.yaml` scan, so nested recipes need a path and a unique basename).
`launch-cluster.sh:45` (no-Ray default), `:24` (`MASTER_PORT=29501`),
`:95-103`/`:229-253` (usage and parsing), `:389` (value-flag validation),
`:1290-1303` + `:1771-1812` (per-node `--nnodes/--node-rank/--master-addr/--master-port`,
`--headless` for rank ≥ 1), `:1346-1377` (default cluster env), `:1557-1567`
(container flags: `--gpus all -d --rm`, `--privileged`, ulimits, `--ipc=host`),
`:1613-1622` (mods on head **and** workers), `:1826-1848`
(`required_nodes = tp*pp*dp`, silent trimming of extra peers).

**Topology and discovery** — `cluster_topology.py:79-85` (`validate_launch` only with
`CLUSTER_LINKS`, ring pins only at ≥4 nodes), `autodiscover.sh:98-101`
(`--eth-if` + `--ib-if` short-circuit), `:104-231` (accepts only 2 or 4 Up CX7 ports —
the two-node misread), `docs/NETWORKING.md:606-645` (`ib_write_bw` procedure).

**Mods** — `mods/qwen4/README.md:1-17` (what the mod adds; verified against vLLM
revision `df2accab4`), `mods/qwen4/run.sh:1-25` (resolves site-packages without
importing vLLM; `git apply --check` ⇒ fail-closed, `exit 1` aborts container prep),
`mods/qwen4/qwen4-runtime.patch` (registers `Qwen4MoeForConditionalGeneration` →
`ple_layer_ids`, `model_type qwen4_moe` → `Qwen4ExpConfig`, `tokenizer_mode=qwen4`,
`Qwen4Renderer`, `Qwen4Parser` reasoning + tool adapters, engram / cudagraph /
`parallel_state` wiring). Mod requirement table for `kv-cache-prealloc-cleanup`,
`gpu-mem-util-gb`, `fix-eagle-fine-prefix`, `instanttensor-*`, `memory-profile` from
`mods/*/README.md`. Methodology reused from
`mods/fix-eagle-fine-prefix/README.md:84-113` (three runs, `pp=2048`, `tg=256`,
8K/16K/32K, coherence checks).

**Images and build lanes** — `Dockerfile:124` (FlashInfer built from source),
`:307-308` (regular lane: `vllm-project/vllm@main` + PyTorch 2.14), `:389` and
`docker/patches/qwen3.8/vllm/` (regular-lane patch series; `draft_lm_head_quantization`
appears in `03-pr59740-60226.patch`, `04-pr60068.patch`, `21-pr60226-static-rows.patch`
— grep-verified; `index_share_for_mtp_iteration`, `indexer_kv_dtype`,
`language_model_only` and `engram` appear in **no** patch, so they are upstream-only
features whose presence depends on the nightly you actually pull),
`build-and-copy.sh:10-11` (the only two images), `:28-43`/`:883-935` (B12X lane pins
`local-inference-lab/vllm@dev/karmic-kraken`, FlashInfer `9873d7a3…`, PyTorch 2.13).

**Test harness before touching it** — `tests/test_recipes.sh` (`verify_recipe_args`
`:1156`, `verify_cluster_args` `:1275`, `main()` `:1597+`, `extract_vllm_command`,
`extract_launch_cmd`, `find_solo_recipe`, `set +e` by design),
`tests/expected_commands.sh` (opt-in expected-argument lists, never auto-discovered),
`tests/test_instanttensor_zero_copy_mod.sh` (style template for the new test). Nothing
enumerates `mods/`, no test reads `docs/` or `README.md`, and no test asserts recipe
counts or an exact `--list`, which is why adding recipes and docs is safe.

**Checkpoints, verified against the Hugging Face API** (re-run these to re-verify):

```bash
curl -s https://huggingface.co/api/models/local-inference-lab/Qwen4-35B-A3B-NVFP4 | jq '{sha,config, safetensors, usedStorage}'
curl -s https://huggingface.co/api/models/ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid | jq '{sha,config}'
```

- `local-inference-lab/Qwen4-35B-A3B-NVFP4` — rev `ec22828e5c35e505b43c195133deb49a97e1c851`,
  `architectures: [Qwen4MoeForConditionalGeneration]`, `model_type: qwen4_moe`,
  `quant_method: modelopt` with `ignore` entries for every `mtp.*` module (this is why
  `--moe-backend b12x` aborts), tags `nvfp4 mxfp8 quantization-aware-distillation
  multimodal`, 9 shards, safetensors element counts `U8 53,796,433,920 /
  F8_E4M3 2,074,017,792 / BF16 952,121,968`, ships `tokenizer-compat/`,
  `tokenization_qwen4.py`, `encoding_qwen4.py`, `processing_qwen4.py`, `tiktoken.model`.
- `ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid` — rev `deb4af6c90d38a311befb956cfd2d4e61cf19b2f`,
  same architecture, `modelopt`, quantized targets
  `linear_attn.in_proj_qkv|in_proj_z|out_proj`, `mlp.shared_expert.*`,
  `self_attn.{q,k,v,o}_proj` (dense FP8, routed experts NVFP4), tags
  `nvfp4 fp8 modelopt dgx-spark gb10`, `pipeline_tag: text-generation`.
- `architectures` is what `mods/qwen4` registers, so both checkpoints resolve on
  `vllm-node`. `nvidia/*` and `Inferact/*` Qwen4 checkpoints do not exist (HF API
  `author=nvidia&search=Qwen4` → `[]`).

**Research subagents used** (their transcripts live in the *originating* omp session on
the workstation — `history://RecipeSchemaScout`, `history://LauncherScout`,
`history://TestHarnessScout`, `history://ModsPerfScout`, `history://RepoPerfEvidenceScout`,
`history://Qwen4ModelScout` — and are **not** available to you on the Spark, which is
precisely why this file carries their conclusions inline): recipe schema semantics,
launcher/cluster behaviour, test-harness contracts, mod requirements and their
hard-coded prerequisites, in-repo performance evidence (or the absence of it), and the
Qwen4 checkpoint/image fidelity survey.

---

## 11. Decision records

Format: decision, rejected alternatives, evidence, and the condition that should reopen it.

**D1 — Serve `Qwen4-35B-A3B`.** Rejected: Qwen3.6-35B-A3B (same class, weaker
benchmarks), Nemotron-3.5-Lightning-30B-A3B and Gemma-4-26B-A4B (higher aggregate
throughput, worse per-user latency, and they are already covered by existing recipes),
gpt-oss-120b (5.1 B active), Qwen3.6-27B dense (81 tok/s ceiling), Llama-3.1-8B NVFP4
(fastest, weakest model). Evidence: [§1](#1-fastest-model-with-the-least-loss-against-bf16).
Reopen if: your workload is throughput-only and quality is capped by something else.

**D2 — Ship two checkpoints, not one.** The question "fastest with the least loss to
BF16" is a quantization question, so the Pareto checkpoint gets its own recipe instead
of being a CLI override of the other one — `model:` and the served id are not
templated, so overriding them means editing the file anyway. Rejected: three recipes
(the third, `HisyamN`, is a two-line `sed` instead —
[§1 switching](#switching-the-checkpoint)); official FP8 as the default (lowest
quality risk but ~2× slower decode — kept as the documented fallback). Reopen if: your
quality gate rejects the hybrid, or the pinned `local-inference-lab` WIP QAD artifact
measurably regresses.

**D3 — `vllm-node` only.** Rejected `vllm-node-b12x`: that fork's registry contains
only `Qwen4Exp*`, so `Qwen4MoeForConditionalGeneration` will not resolve, and
`--load-format b12x` / `--gdn-decode-kernel b12x` do not exist upstream. Reopen if: the
b12x lane gains Qwen4 registration upstream.

**D4 — TP=2 across the pair.** Rejected PP=2 (0.74–1.02× of TP's peak, no unloaded
latency gain), two solo replicas as the default (highest aggregate at high
concurrency, cannot hold a latency SLO, and there is no built-in load balancer),
single Spark with BF16 weights (strictly worse than NVFP4 on one box). Evidence:
[§2](#2-two-sparks-how-to-split). Reopen if: measured TTFT dominates and prompts span
multiple prefill chunks (PP), or you only ever run ≥32-way concurrency (two solo replicas).

**D5 — `--kv-cache-dtype fp8` default, `nvfp4` behind a probe.** NVFP4 KV is the
trained-in format and roughly doubles the pool, but SM121 support depends on kernel
sources the image may or may not carry, and two field reports failed outright.
Ship the safe default, provide the probe and the flip. Reopen: probe passes → promote.

**D6 — MTP with 2 drafts, shared indexer, NVFP4 draft head.** Rejected: 3 drafts
(default in the baseline recipe; worse aggregate), no speculation (loses 40–50 % at
multi-stream), BF16 draft head (made MTP slower than no MTP at all). Reopen if: your
acceptance rate on single-stream code is high and aggregate does not matter → try 3.

**D7 — Engram table on disk by default.** Rejected host-RAM default (doubles a 20.5 GiB
allocation across two nodes on a 128 GB unified pool) and GPU-resident (costs ~20 GiB
of the pool you want for KV, worth only ~+4 %). Reopen if: local NVMe is slow or the
measured penalty exceeds the published 2–7 %.

**D8 — Explicit `--max-num-batched-tokens 8192`.** Rejected leaving vLLM's default
(2048 on GB10 because NVML reports no memory total). Reopen if: prefill queueing appears.

**D9 — No Ray (launcher default).** Rejected `--ray` as the default because this
repository treats no-Ray as faster to start, while the published two-GB10 study used
Ray for coordination — a genuine open question, so it is Tier 2 row 20. Reopen if:
worker ranks fail to join, or no-Ray throughput is measurably worse.

**D10 — FlashInfer autotune off by default.** Conflicts with the +47 % c=1 measurement
for turning it on; startup determinism and multi-node hang avoidance won *for the
shipped default*, with the flip as Tier 2 row 11. Reopen first of all Tier 2 items.

**D11 — CPU pinning as an opt-in flag, not a recipe default.** The winning core list is
firmware- and topology-specific (`lscpu -e`), and pinning the wrong cores is worse than
nothing; a hard-coded `cpuset_cpus` in a shipped recipe would be wrong for most hosts.

**D12 — No new mod shipped for SM121 NVFP4 KV.** It patches numerics-affecting kernels
and must be derived from the FlashInfer tree inside the actual image; writing it blind
would be an unverifiable guess. Proposal A5 carries the design.

**D13 — Additive-only edits with default-off gates.** Every existing recipe must
generate a byte-identical command; verified by comparing the branch against a clean
`git archive HEAD` checkout ([§12](#12-verification-record)).

---

## 12. Verification record

All checks were run on macOS arm64 with a PyYAML venv
(`PATH=/tmp/spark-vllm-agent-venv/bin:$PATH`, `PYTHON=<venv>/bin/python` where the
script honours it). The right-hand column is the same command run against a pristine
`git archive HEAD` checkout in `/tmp`, to separate regressions from pre-existing state.

| Check | This branch | `5f9e530` baseline |
| --- | --- | --- |
| `tests/test_recipes.sh` | **72 passed / 0 failed / 0 skipped** | 68 passed / 0 failed |
| `tests/test_qwen4_dual_recipes.sh` (new) | **91 passed / 0 failed**, exit 0 | file does not exist |
| `bash -n` on `launch-cluster.sh`, `tests/test_recipes.sh`, `tests/test_qwen4_dual_recipes.sh`, `tests/expected_commands.sh` | clean | n/a |
| `python3 -m py_compile run-recipe.py` | clean | n/a |
| YAML parse of both recipes + the workflow file | clean | n/a |
| `tests/test_run_recipe.py` | OK | OK |
| `tests/test_launch_cluster_image_sync.sh`, `test_launch_cluster_vllm_pr.sh`, `python3 tests/test_launch_cluster_networking.py` | OK | OK |
| `tests/test_launch_cluster_earlyoom.sh` | FAIL | **FAIL** — pre-existing: the fixture runs container-side scripts with `PATH="$CONTAINER_DIR/bin"` (`:80`) and `touch` is not stubbed there |
| `python3 tests/test_cluster_topology.py` | 7 failures | **7 failures** — pre-existing: `hf-download.sh` calls GNU `realpath -m`, which BSD `realpath` rejects; expect it to pass on Ubuntu |

**Launcher flag proof (stubbed `docker`).** Because there is no Docker here,
`--cpuset-cpus` was verified by putting a logging `docker` stub on `PATH` and running
`./launch-cluster.sh --solo --config <empty.env> -t testimage --launch-script <stub>`,
then grepping the captured `docker run` argument vector:

| Invocation | `--cpuset-cpus` in `docker run` |
| --- | --- |
| `--cpuset-cpus "5-9,15-19"` | present, value exact |
| `--cpuset-cpus=7` | present |
| `VLLM_SPARK_CPUSET_CPUS=0-3` (no flag) | present |
| no flag, no env | **absent** (the non-breaking property) |
| `--cpuset-cpus "5-9;rm -rf /"` | rejected before any `docker run`, exit 1 |
| `--cpuset-cpus "5-9,15-19" --non-privileged` | present (the resource-args branch too) |

**Not verified, and therefore the next agent's responsibility:** every launch on real
hardware; whether the pulled `vllm-node` accepts `--engram-config`,
`--attention-config.indexer_kv_dtype`, `--kv-cache-dtype nvfp4`; KV token counts; GPU
footprint; RoCE allreduce engagement; MTP acceptance; the accuracy of any
measured-external number above.

---

## 13. Resuming on a DGX Spark: ordered work plan

Run the phases in order. Each phase has a gate; do not advance through a failed gate —
record the failure in [§14](#14-results-log-template) and work the
[fallback table](#fallback-table--if-the-first-launch-fails-remove-the-flagged-item-and-retry)
instead.

```mermaid
flowchart TD
    P0[P0 environment gate] --> P1[P1 static gate: tests + dry-runs]
    P1 --> P2[P2 image and model on both nodes]
    P2 --> P3[P3 capability probe inside vllm-node]
    P3 --> P4[P4 first two-node launch, fp8 KV]
    P4 --> G1{healthy + KV tokens reported + NET/IB}
    G1 -->|no| F[apply fallback table, relaunch]
    F --> P4
    G1 -->|yes| P5[P5 baseline benchmark, both prompts]
    P5 --> G2{quality gate passes}
    G2 -->|no| R[fall back to official FP8 checkpoint]
    R --> P5
    G2 -->|yes| P6[P6 Tier-2 ladder, one change per run]
    P6 --> P7[P7 promote or revert; commit findings]
```

### P0 — Environment gate

```bash
cat /etc/nv_tegra_release; nvidia-smi --query-gpu=name,memory.total --format=csv
lscpu -e; free -h; df -h ~/.cache/huggingface
docker info >/dev/null && echo docker-ok
ibdev2netdev; ip -br a
python3 -c 'import yaml; print("pyyaml ok")'   # or let ./run-recipe.sh install it
```

Gate: Docker usable, ≥1 Spark per node, local NVMe with room for the checkpoint
(31.95 GiB NVFP4, ~61.4 GiB hybrid, 105.87 GiB BF16 — plus the n-gram table if you
choose disk offload), `free -h` showing the head keeps ≥20 GiB available with nothing
running, and both CX7 links `Up`.

### P1 — Static gate (no hardware state touched)

```bash
git status --short && git log --oneline -3
./tests/test_recipes.sh                 # 72 pass
./tests/test_qwen4_dual_recipes.sh      # 91 pass
./run-recipe.sh qwen4-35b-a3b-nvfp4-cluster --dry-run --config /dev/null -n 10.0.0.1,10.0.0.2
./run-recipe.sh qwen4-35b-a3b-hybrid-cluster --dry-run --config /dev/null -n 10.0.0.1,10.0.0.2
./run-recipe.sh qwen4-35b-a3b-nvfp4-cluster --dry-run --config /dev/null --solo   # must be refused
```

Gate: expected output shape — `Container: vllm-node`,
`Cluster only: Yes (model too large for single node)`, both nodes listed with head and
worker, `Solo mode: False`, `Ray mode: False`, a `vllm serve …` block containing
`--tensor-parallel-size 2`, and a launcher line containing
`--apply-mod mods/qwen4` and `-e VLLM_ENABLE_ROCE_ALLREDUCE=1`.

### P2 — Image and model on both nodes

```bash
# head node only; --setup builds/copies the image and distributes model + image
./run-recipe.sh qwen4-35b-a3b-nvfp4-cluster --setup --earlyoom
```

Discovery first if `.env` does not exist yet (`./run-recipe.sh --discover`), and if it
misreads the pair, pass `--eth-if` **and** `--ib-if` explicitly with `-n HEAD,WORKER`
for that run. Gate: `docker images | grep vllm-node` on **both** nodes, identical image
id (`docker image inspect --format '{{.Id}}' vllm-node`), and the model directory
present on both. Never use `--force-build`/`--force-download`, never delete an existing
model directory, never overwrite an existing `.env`.

### P3 — Capability probe (cheap, no model load)

```bash
docker run --rm --gpus all vllm-node python3 -c 'import vllm; print(vllm.__version__)'
docker run --rm --gpus all vllm-node vllm serve --help 2>&1 | \
  grep -E 'engram-config|attention-config|kv-cache-dtype|language-model-only|max-num-batched-tokens'
docker run --rm --gpus all vllm-node python3 -c \
  'import dataclasses; from vllm.config import CacheConfig; print([f.name for f in dataclasses.fields(CacheConfig)])'
```

Record the vLLM version and which of the four flags exist; that determines which
fallback rows you will need, and whether A5 is required.

### P4 — First two-node launch

```bash
./run-recipe.sh qwen4-35b-a3b-nvfp4-cluster --earlyoom --nccl-debug INFO
docker logs vllm_node 2>&1 | tail -100
```

Gate, all four: (a) engine ready without a worker-rank exit; (b) the log reports a KV
token count — write it down, it is the denominator for every later decision;
(c) `NET/IB` on all rails, not `NET/Socket`; (d) `docker exec vllm_node nvidia-smi`
shows both GPUs with weights resident on both nodes. Expect the first start to take
minutes; `VLLM_ENGINE_READY_TIMEOUT_S=1800` is already set.

### P5 — Baseline measurement

Follow [§6](#6-verification-protocol) exactly: warm up and discard, then c=1 and c=8,
prose **and** code, thinking on **and** off, three runs, `pp=2048`, `tg=256`. Record
the eight fields in [§14](#14-results-log-template). Then the quality gate — GSM8K +
MMLU-Pro + IFEval + MATH-500 subset plus a tool-calling set, paired per question
against whatever you treat as reference. Gate: pooled delta's confidence interval
crosses zero and no abstention/hallucination collapse (the failure mode 4-bit actually
has, per [§1](#1-fastest-model-with-the-least-loss-against-bf16)).

### P6 — Gated ladder, one change per run

Try in this order; keep a change only if the effect beats run-to-run noise **and** the
quality gate still passes: 11 autotune-on → 12 NVFP4 KV (only if P3 says the kernels
exist) → 13 CPU pinning (`--cpuset-cpus`, after `lscpu -e`) → 14 n-gram placement →
15 `--max-num-seqs 32` → 16 `--language-model-only` → 18 `--quantization
modelopt_mixed` → 19 instanttensor → 20 `--ray` → 24 Rust frontend → 17 b12x MoE
**with MTP off** (prefill-shaped load only) → 26 expert parallel (expected negative;
run it once to settle it).

Rules: one variable per run, always with a control on the same day, `--dry-run` first
to see what you are about to launch, and never bake an experimental flag into the
recipe file until it has survived a control comparison — use `--` passthrough while
experimenting, then move it into the recipe in a separate commit with the measured
delta in the commit message.

### P7 — Decide, record, commit

Promote a change by editing the recipe and updating the
[Tier 1/Tier 2 tables](#4-optimization-ladder) with your own numbers and the date. If
the hybrid checkpoint wins your gate, say so in `recipes/README.md` and drop its
EXPERIMENTAL header. If `mods/qwen4` failed to apply (its README pins vLLM
`df2accab4` while the regular lane builds `main`), that is proposal A4 — report the
failing hunk rather than hacking around it. Commit with the results log appended to
this file, so the next agent inherits measurements instead of promises.

---

## 14. Results log template

Append one row per run; do not overwrite rows. Keep the raw command line with each row.

```markdown
| Date | Recipe | Image id / vLLM rev | Checkpoint rev | KV tokens | GPU GiB | c=1 tok/s | c=8 tok/s | TTFT ms | Accept % | MemAvailable floor | Change under test | Verdict |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| | qwen4-35b-a3b-nvfp4-cluster | | | | | | | | | | baseline | |
```

Also save, per finding: the exact failing or succeeding command, the log excerpt, and
which of the labels in [§0.3](#03-claim-labels-used-throughout) your result would move
from measured-external/self-reported/inferred to verified.

### 14.1 On-hardware verification record — 2026-12-11, `edgexpert-1ac1` (head) + `edgexpert-5ead` (worker)

First run on real GB10 hardware (the §0–§12 record above was authored on macOS with no
hardware). **Nothing in §14.1 has been launched** — these are on-hardware static/probe
gates only; every perf/KV/acceptance cell stays deferred to a live TP=2 launch.

Results-log row (perf columns deferred):

| Date | Recipe | Image id / vLLM rev | Checkpoint rev | KV tokens | GPU GiB | c=1 tok/s | c=8 tok/s | TTFT ms | Accept % | MemAvailable floor | Change under test | Verdict |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 2026-12-11 | qwen4-35b-a3b-nvfp4-cluster-nomod | `f9cd35f92936` / 0.35.0rc1.dev754+g17abfae3a.d20261210 | `ec22828e…c851` | deferred | deferred | deferred | deferred | deferred | deferred | 24 GiB idle head | pre-launch verification (P0/P1/P3) | passed |

Environment (verified here): `NVIDIA GB10`, aarch64, Ubuntu 24.04; two Sparks
`edgexpert-1ac1` (`169.254.170.148`, head) ↔ `edgexpert-5ead` (`169.254.163.17`, worker),
CX7 RoCE on `enp1s0f0np0` with `roceP2p1s0f0,rocep1s0f0` Up. Fast CPU cores (3900 MHz
Cortex-X925) are **5-9,15-19**, confirming the `--cpuset-cpus "5-9,15-19"` examples are
correct for this firmware. Idle head `MemAvailable` ≈ 24–31 GiB.

Gates run:

| Check | Command | Result | Moves a label |
| --- | --- | --- | --- |
| P1 recipe suite | `./tests/test_recipes.sh` | **72 passed / 0 failed** (matches §12; the two macOS-only §12 failures do **not** reproduce on Ubuntu) | verified here |
| P1 guardrail | `./tests/test_qwen4_dual_recipes.sh` | **97 passed / 0 failed** | verified here |
| P1 dry-runs | both recipes `--config /dev/null -n 10.0.0.1,10.0.0.2 --dry-run` + `--solo` | correct shape; `--solo` refused with `requires cluster mode` | verified here |
| Stale image | `docker image inspect vllm-node` | `55195ce30cd0`, **built 2026-09-23**, registry has `Qwen4Exp*` only, **no `Qwen4MoeForConditionalGeneration`** | verified here |
| Fresh prebuilt | `docker pull eugr/spark-vllm:latest` | `f9cd35f92936`, **2026-12-10**, vLLM `0.35.0rc1.dev754+g17abfae3a.d20261210` | verified here |
| Native Qwen4 arch | registry probe on fresh image | **`Qwen4MoeForConditionalGeneration` registered natively** | moves §3/§8 “needs mod” → **superseded** |
| Native Qwen4 modules | `find_spec` on fresh image | `vllm.parser.qwen4`, `vllm.renderers.qwen4`, `vllm.reasoning.qwen4_engine_reasoning_parser`, `vllm.tool_parsers.qwen4_engine_tool_parser`, `vllm.config.engram` all present | verified here |
| Recipe flags parse | `vllm serve __dummy__ <all recipe flags>` (GPU) | no argparse error; reaches HF model resolution → **every flag accepted**, incl. `--engram-config`, `--attention-config.indexer_kv_dtype`, `--tokenizer-mode/--reasoning-parser/--tool-call-parser qwen4`, Qwen4 MTP `--speculative-config` | moves §10 “upstream-only, depends on nightly” → **verified present on Dec-10** |
| `mods/qwen4` applies? | `git apply --check` on both images | **does NOT apply** to Sept *or* Dec-10 (redundant once upstream merged it) | §7 **A4 confirmed** |
| Checkpoint gating | HF API `…/Qwen4-35B-A3B-NVFP4` | `private=false gated=false`, `arch=[Qwen4MoeForConditionalGeneration]`, 32 files / **32.0 GiB** → no HF token needed | verified here |

Two launch blockers found and mitigated (neither required touching the running service):

1. **Stale shipped `vllm-node`.** The locally-present regular image predates Qwen4 and
   fails to resolve the checkpoint. Mitigation: use the current prebuilt
   `eugr/spark-vllm:latest` (2026-12-10), which serves Qwen4 natively.
2. **`mods/qwen4` is obsolete *and* launch-fatal on the current image.** `run.sh` does
   `git apply --check` → `exit 1` when the (now-redundant) patch does not match;
   `launch-cluster.sh` turns a failing mod into `cleanup; return 1`, and both the Qwen4
   and the co-located service use the default container name **`vllm_node`**, which
   `launch-cluster.sh` `docker stop`s on head+workers. Running the committed recipe as-is
   would therefore stop the live service, fail at the mod, and leave nothing running.
   Mitigation: a **mod-free** recipe variant `recipes/qwen4-35b-a3b-nvfp4-cluster-nomod.yaml`
   (`mods: []`) — dry-run confirms no `--apply-mod`, `--tensor-parallel-size 2` intact.

Operational constraint that shapes every launch: **this cluster is self-hosted** — the
`vllm_node`/`vllm-node-b12x` container serving `nvidia/Qwen3.8-Flash-Next-FP4-Local`
(TP=2, both nodes) is the model backing the agent doing this work. Any cutover must be
run from a plain shell, not through the agent, and Qwen3.8 is restored with
`./run-recipe.sh qwen3.8-flash-next-nvfp4-cluster --ray --earlyoom --nccl-debug INFO`.

Pre-staged for the operator (additive, non-destructive): `.env` (pinned
`CLUSTER_NODES`/`ETH_IF`/`IB_IF`/`COPY_HOSTS` to defeat the §2 two-node autodiscovery
misread) and the no-mod recipe variant above. `./run-recipe.sh
qwen4-35b-a3b-nvfp4-cluster-nomod --download-only` populates the 32 GiB checkpoint on
both nodes.

**Still unverified (needs a live launch, per §13 P4–P6):** engine-ready without a
worker-rank exit; KV token count; `NET/IB` on all rails; both-GPU weight residency;
MTP acceptance; tok/s; and the §8#1 NVFP4-KV-on-SM121 probe (`--kv-cache-dtype nvfp4`).
`mods/qwen4`'s `parallel_state.py` engram/cudagraph wiring is now only exercised if the
native `vllm.config.engram` path is equivalent — if `--engram-config '{"disk_offload":
true}'` fails at startup, drop it and re-measure (host-RAM n-gram table, ~20 GiB/node).

---

## 15. Sources

Repository (file:line cited inline): `run-recipe.py`, `launch-cluster.sh`,
`cluster_topology.py`, `build-and-copy.sh`, `Dockerfile`, `autodiscover.sh`,
`mods/qwen4/{README.md,run.sh,qwen4-runtime.patch}`,
`recipes/qwen4-35b-nvfp4.yaml`, `recipes/qwen3.8-flash-next-nvfp4-cluster.yaml`,
`tests/test_recipes.sh`, `README.md`, `recipes/README.md`, `docs/NETWORKING.md`,
`docker/patches/qwen3.8/`.

External:

- [arXiv:2611.20289 — Benchmarking LLM Inference on Desktop-Scale NVIDIA Grace Blackwell Clusters](https://arxiv.org/html/2611.20289) — TP=2 vs PP=2 vs replication on two GB10 over RoCEv2, NCCL microbenchmarks, precision ladders.
- [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [HF release post](https://huggingface.co/blog/qwen4) — architecture, parameter split, context, sampling defaults.
- [vLLM day-0 Qwen4 blog](https://vllm-project.github.io/2026-12-04/qwen4-35b-a3b.html) and [official recipe YAML](https://raw.githubusercontent.com/vllm-project/vllm/main/recipes/models/Qwen/Qwen4-35B-A3B.yaml) — recommended flags, GB10 overrides, NVFP4 KV, troubleshooting.
- [NVIDIA forum: Qwen4-35B-A3B on one DGX Spark, NVFP4/FP8 hybrid with MTP](https://forums.developer.nvidia.com/t/391329) — paired quality versus BF16, MTP depth sweep, engram placement sweep, draft-head precision sweep.
- [aarsh21/Qwen4-35B-A3B-DGX-Spark](https://github.com/aarsh21/Qwen4-35B-A3B-DGX-Spark) — controlled A/B of draft-head quantization, CPU pinning, MTP depth, NVFP4 KV; measured bandwidth ceiling.
- [smfworks/qwen4-dgx-spark](https://github.com/smfworks/qwen4-dgx-spark) — official FP8 checkpoint on one Spark, memory headroom, GB10 presets.
- [MhaWay/Qwen4-Hybrid-Spark](https://github.com/MhaWay/Qwen4-Hybrid-Spark) and [NVIDIA forum HOWTO, SM121a NVFP4 KV](https://forums.developer.nvidia.com/t/391203) — SM121a CAKE patch, DFlash2, hybrid precision map.
- [NVIDIA Model-Optimizer: Qwen3.6-35B-A3B W4A4 PTQ + QAD](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/megatron_bridge/tutorials/Qwen3.6-35B-A3B/README.md) — paired quant-versus-BF16 accuracy, abstention and output-length costs, W4A16-versus-W4A4 throughput.
- [vllm-project/vllm#72239](https://github.com/vllm-project/vllm/issues/72239) — `--moe-backend b12x` versus the unquantized MTP MoE layer.
- [vLLM b12x backend docs](https://docs.vllm.ai/en/latest/features/quantization/b12x/) — supported MoE configurations, no expert parallelism.
- [PRs #59791](https://github.com/vllm-project/vllm/pull/59791), [#64199](https://github.com/vllm-project/vllm/pull/64199), [#72087](https://github.com/vllm-project/vllm/pull/72087) — NVFP4 KV on SM12x for QSA.
- Community Qwen4-35B-A3B checkpoints cited in the tables, all self-reported and none
  reproduced here — browse the set at
  [Hugging Face model search: Qwen4-35B-A3B](https://huggingface.co/models?search=Qwen4-35B-A3B):
  `HisyamN/Qwen4-35B-A3B-NVFP4` (stock-vLLM Spark throughput ladder),
  `RadixArk/Qwen4-35B-A3B-NVFP4` and `RadixArk/Qwen4-35B-A3B-Dflash2`,
  `MJPansa/Qwen4-35B-A3B-NVFP4-QAD`, `vrfai` FP8 and NVFP4, `Pilcothink` INT4 AutoRound,
  `Mohammed-nabulsi` AWQ W4A16, `AjelixAI` NVFP4 (b12x backend measurements),
  `IteraCompute` NVFP4 and MXFP4, `cfkydev/Qwen4-35B-A3B-NVFP4-DGX-Spark` (SGLang-only),
  `ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid`, `local-inference-lab/Qwen4-35B-A3B-NVFP4`.
