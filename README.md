# vllm-steady-bench

Clean, reproducible steady-state Decode benchmarking, Ascend profiler analysis, and interactive HTML reporting for **vLLM / vLLM-Ascend** services (single-node, multi-rank DP/EP clusters, 1P1D proxies, or Mock-KV pure-Decode clusters).

## Why This Methodology?

Standard throughput scripts often suffer from 5–20% run-to-run jitter and up to +15% artificial inflation at large batch sizes due to first-second intake bursts. `vllm-steady-bench` eliminates these artifacts via five core pillars:

1. **Per-BS Isolation & Warmup**: Runs a lightweight `warm-bs{N}` stage right before each batch size's measurement rounds to warm ACLGraph / CUDA Graph, KV block pools, and HTTP connections.
2. **Long Clean Steady Windows**: Configures per-BS `output_tokens` (e.g., `8:5120, 16:4096, 32:3072, 64:2048, 128:1280, 256:1024`) so every BS maintains a clean 10–15s steady window after trimming.
3. **Per-Rank Independent Timestamps + Uncertainty Filter + Head/Tail Trimming**:
   - Records `t_ret = time.monotonic()` per rank immediately upon `/metrics` return.
   - Drops snapshots with `uncertainty_s > 0.05s`.
   - Trims the first `1.5s` (eliminating ramp-in burst spikes) and last `0.5s` (excluding drain-out edges).
   - Computes `sum(delta_tokens_r / delta_t_r)` across all ranks with min/median/max spread cross-checks.
4. **Zero-Interference Steady-State Profiling**: Optionally captures `/start_profile` → `/stop_profile` traces **after** performance rounds complete, triggered only once steady state exceeds `head_trim_s`, and parses Ascend SQLite DBs (`analysis.db` + `ascend_pytorch_profiler_0.db`).
5. **Instant Markdown + Standalone Interactive HTML Reports**: Generates GitHub-ready tables and zero-CDN interactive HTML charts with **Best / Mean / R2-R3** toggles and multi-run A/B comparisons.

## Installation

```bash
pip install -e .
```

## Quick Start

### 1. Run against a vLLM service (Standard or Mock-KV Pure Decode)

```bash
# Standard vLLM / 1P1D proxy
vllm-steady-bench run \
  --urls http://127.0.0.1:8000 \
  --model my-model \
  --batches 8,16,32,64,128,256 \
  --rounds 3 \
  --out ./runs/my-run

# Mock-KV pure Decode cluster (MooncakeHybridConnector with local_decode_benchmark=true, PR #25981)
vllm-steady-bench run \
  --urls http://10.0.0.1:21100,http://10.0.0.1:21101 \
  --model dsv4_1 \
  --mode mock-kv \
  --prompt-tokens 131072 --prefix-tokens 126976 \
  --output-by-bs 8:5120,16:4096,32:3072,64:2048,128:1280,256:1024 \
  --profile \
  --out ./runs/ep64-w4a8

# Virtual-KV pure Decode cluster (MooncakeConnectorV2 with do_virtual=true, RFC #23632 / PR #22557)
vllm-steady-bench run \
  --urls http://10.0.0.1:21100,http://10.0.0.1:21101 \
  --model dsv4_1 \
  --mode virtual-kv \
  --prompt-tokens 131072 --prefix-tokens 126976 \
  --output-by-bs 8:5120,16:4096,32:3072,64:2048,128:1280,256:1024 \
  --out ./runs/ep64-virtual
```

### 2. Re-analyze a raw `metrics.jsonl` (including rolling throughput audit)

```bash
vllm-steady-bench analyze ./runs/ep64-w4a8/bs256-round1/metrics.jsonl --batch 256
```

### 3. Compare multiple runs & generate interactive HTML report

```bash
vllm-steady-bench compare \
  --run "POD W4A4=./pod-w4a4-results.json" \
  --run "POD W4A8=./pod-w4a8-results.json" \
  --ref ./examples/deepinfer_ref.json \
  --metric best \
  --markdown ./comparison.md \
  --html ./comparison.html
```

### 4. Summarize Ascend `torch_npu.profiler` SQLite DBs

```bash
vllm-steady-bench profile-summary /path/to/rank-0/profile-all-bs
```
