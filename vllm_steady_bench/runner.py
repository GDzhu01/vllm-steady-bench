"""[Role] Async HTTP Decode benchmark driver for single-node or multi-rank vLLM services.
[Invariants]
- Supports both `standard` mode (ordinary /v1/completions) and `mock-kv` mode (kv_transfer_params handoff).
- Per-BS isolation: runs lightweight per-BS warmup before `rounds` steady-state repetitions.
- Records per-rank monotonic timestamps immediately upon /metrics HTTP return.
- Optional profiling triggers /start_profile only after >= head_trim_s in steady full-batch state.
[Timeouts & Locks] Explicit per-request and per-stage aiohttp timeouts; atomic .tmp->replace file writes.
[Side-Effect Policy] Writes stage artifacts (metrics.jsonl, summary.json, results.json) under output_dir only.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

from .metrics import compute_stage_summary, is_full_batch, sum_delta

NAMES = (
    "num_requests_running",
    "num_requests_waiting",
    "generation_tokens_total",
    "spec_decode_num_drafts_total",
    "spec_decode_num_accepted_tokens_total",
    "spec_decode_num_draft_tokens_total",
    "prefix_cache_hits_total",
)
METRIC_RE = re.compile(r"^vllm:(\w+)(?:\{[^}]*\})? ([^ ]+)$")
DEFAULT_HANDOFF = {
    "do_remote_prefill": True,
    "do_remote_decode": False,
    "remote_engine_id": "mock-local",
    "remote_host": "127.0.0.1",
    "remote_port": 1,
    "remote_block_ids": [[1]],
    "remote_ptp_size": 1,
}


@dataclass
class BenchConfig:
    urls: list[str]
    model: str
    out_dir: Path
    batches: list[int] = field(default_factory=lambda: [8, 16, 32, 64, 128, 256])
    rounds: int = 3
    prompt_tokens: int = 4096
    prefix_tokens: int = 3072
    output_by_bs: dict[int, int] = field(default_factory=dict)
    default_output: int = 1024
    warmup_output: int = 128
    mode: str = "standard"  # "standard" | "mock-kv" | "virtual-kv"
    max_uncertainty_s: float = 0.05
    head_trim_s: float = 1.5
    tail_trim_s: float = 0.5
    poll_interval_s: float = 0.20
    enable_profile: bool = False
    profile_duration_s: float = 1.1
    seed: int = 0


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_payload(
    *,
    model: str,
    stage_id: int,
    slot: int,
    max_batch: int,
    prompt_tokens: int,
    prefix_tokens: int,
    output_tokens: int,
    mode: str,
) -> bytes:
    tag = stage_id * max(max_batch, 1) + slot
    prefix = [1000 + i % 509 for i in range(min(prefix_tokens, prompt_tokens))]
    rem = max(0, prompt_tokens - len(prefix))
    suffix = ([3000 + tag, 3500 + tag] + [1600 + (i + tag) % 503 for i in range(max(0, rem - 2))])[:rem]
    req: dict[str, Any] = {
        "model": model,
        "prompt": prefix + suffix,
        "temperature": 0,
        "ignore_eos": True,
        "stream": False,
        "max_tokens": output_tokens,
    }
    if mode == "mock-kv":
        req["kv_transfer_params"] = {**DEFAULT_HANDOFF, "remote_request_id": f"mock-local-{tag}"}
    elif mode == "virtual-kv":
        # Compatible with vllm-ascend RFC #23632 / PR #22557 (MooncakeConnectorV2 Pull & Layerwise Push)
        req["kv_transfer_params"] = {
            "do_remote_prefill": True,
            "do_virtual": True,
            "remote_block_ids": [[0]],
            "remote_host": "127.0.0.1",
            "remote_port": 1,
            "remote_engine_id": "virtual-bench",
            "remote_request_id": f"virtual-bench-{tag}",
            "remote_num_prompt_tokens": prompt_tokens,
        }
    return json.dumps(req, separators=(",", ":")).encode("utf-8")


async def _fetch_metrics(session: aiohttp.ClientSession, url: str, priming: bool = False) -> tuple[float, list[float]]:
    async with session.get(f"{url}/metrics", timeout=aiohttp.ClientTimeout(total=3)) as resp:
        resp.raise_for_status()
        text = await resp.text()
        t_ret = time.monotonic()
        values: dict[str, float] = {}
        for line in text.splitlines():
            m = METRIC_RE.fullmatch(line)
            if m and m[1] in NAMES:
                values[m[1]] = values.get(m[1], 0.0) + float(m[2])
        missing = set(NAMES[:3]) - values.keys()
        if missing and not priming:
            raise RuntimeError(f"{url} metrics missing {missing}")
        return t_ret, [values.get(k, 0.0) for k in NAMES]


async def take_snapshot(
    session: aiohttp.ClientSession, urls: list[str], priming: bool = False
) -> dict[str, Any]:
    start = time.monotonic()
    res = await asyncio.gather(*(_fetch_metrics(session, u, priming) for u in urls), return_exceptions=True)
    errs = [(i, r) for i, r in enumerate(res) if isinstance(r, BaseException)]
    if errs:
        raise RuntimeError(f"Unavailable metrics: {errs[:4]}")
    end = time.monotonic()
    return {
        "time": (start + end) / 2.0,
        "uncertainty_s": (end - start) / 2.0,
        "rank_times": [r[0] for r in res],
        "ranks": [r[1] for r in res],
    }


async def _send_one(
    session: aiohttp.ClientSession, url: str, body: bytes, prompt_tokens: int, output_tokens: int
) -> None:
    async with session.post(f"{url}/v1/completions", data=body, headers={"Content-Type": "application/json"}) as resp:
        if resp.status != 200:
            raise RuntimeError(f"{url} HTTP {resp.status}: {(await resp.text())[:500]}")
        usage = (await resp.json())["usage"]
        if usage["completion_tokens"] != output_tokens:
            raise RuntimeError(f"{url} expected completion_tokens={output_tokens}, got {usage}")


async def _profiler_post(session: aiohttp.ClientSession, url: str, op: str, payload: dict | None = None) -> dict:
    t0 = time.monotonic()
    async with session.post(f"{url}/{op}", json=payload, timeout=aiohttp.ClientTimeout(total=180)) as resp:
        body = (await resp.text())[:1000]
        return {"status": resp.status, "body": body, "sent": t0, "finished": time.monotonic()}


async def _capture_profile(
    session: aiohttp.ClientSession, cfg: BenchConfig, stage_dir: Path, before: dict, batch: int
) -> dict:
    info: dict[str, Any] = {"rank": 0, "target_seconds": cfg.profile_duration_s, "before": before}
    try:
        info["start"] = await _profiler_post(session, cfg.urls[0], "start_profile", {"profile_prefix": f"bs{batch}"})
        if info["start"]["status"] == 200:
            info["samples"] = []
            deadline = info["start"]["finished"] + cfg.profile_duration_s
            while time.monotonic() < deadline:
                info["samples"].append(await take_snapshot(session, cfg.urls))
                await asyncio.sleep(min(0.15, max(0.0, deadline - time.monotonic())))
    finally:
        try:
            info["after"] = await take_snapshot(session, cfg.urls)
        finally:
            info["stop"] = await _profiler_post(session, cfg.urls[0], "stop_profile")
            save_json(stage_dir / "profile.json", info)
    if info["start"]["status"] != 200 or info["stop"]["status"] != 200:
        raise RuntimeError(f"Profiler request failed at BS {batch}: {info['start']['status']}/{info['stop']['status']}")
    return info


async def _run_stage(
    session: aiohttp.ClientSession,
    cfg: BenchConfig,
    stage_id: int,
    name: str,
    batch: int,
    prompt_tokens: int,
    output_tokens: int,
    capture: bool,
) -> dict[str, Any] | None:
    stage_dir = cfg.out_dir / name
    stage_dir.mkdir(parents=True, exist_ok=True)
    max_bs = max(cfg.batches)
    bodies = [
        build_payload(
            model=cfg.model,
            stage_id=stage_id + cfg.seed,
            slot=slot,
            max_batch=max_bs,
            prompt_tokens=prompt_tokens,
            prefix_tokens=cfg.prefix_tokens,
            output_tokens=output_tokens,
            mode=cfg.mode,
        )
        for slot in range(batch)
    ]

    # Fire all requests simultaneously with zero artificial stagger
    req_tasks = [
        asyncio.create_task(_send_one(session, url, body, prompt_tokens, output_tokens))
        for url in cfg.urls
        for body in bodies
    ]
    all_done = asyncio.gather(*req_tasks)

    segments: list[list[dict[str, Any]]] = []
    cur_seg: list[dict[str, Any]] = []
    profile_info: dict[str, Any] | None = None

    with (stage_dir / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log_fp:
        while not all_done.done():
            try:
                sample = await take_snapshot(session, cfg.urls, priming=(name == "prime"))
            except (aiohttp.ClientError, TimeoutError, RuntimeError) as exc:
                if len(cur_seg) >= 2:
                    segments.append(cur_seg)
                cur_seg = []
                log_fp.write(json.dumps({"time": time.monotonic(), "error": repr(exc)}) + "\n")
                await asyncio.sleep(cfg.poll_interval_s)
                continue
            log_fp.write(json.dumps(sample, separators=(",", ":")) + "\n")
            if is_full_batch(sample, batch):
                cur_seg.append(sample)
                elapsed = sample["time"] - cur_seg[0]["time"]
                if capture and profile_info is None and elapsed >= cfg.head_trim_s:
                    profile_info = await _capture_profile(session, cfg, stage_dir, sample, batch)
            else:
                if len(cur_seg) >= 2:
                    segments.append(cur_seg)
                cur_seg = []
            await asyncio.sleep(cfg.poll_interval_s)

    await all_done  # propagate any request error
    if len(cur_seg) >= 2:
        segments.append(cur_seg)

    if not name.startswith("bs"):
        return None

    summary = compute_stage_summary(
        stage_name=name,
        batch=batch,
        output_tokens=output_tokens,
        segments=segments,
        profiled=capture,
        profile_ok=bool(profile_info) if capture else False,
        max_uncertainty_s=cfg.max_uncertainty_s,
        head_trim_s=cfg.head_trim_s,
        tail_trim_s=cfg.tail_trim_s,
    )
    save_json(stage_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


async def run_benchmark(cfg: BenchConfig) -> dict[str, Any]:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=1200, connect=60, sock_read=900)
    stages: list[tuple[str, int, int, int, bool]] = []
    if cfg.prefix_tokens > 0:
        stages.append(("prime", 1, min(cfg.prefix_tokens + 1, cfg.prompt_tokens), 1, False))
    for bs in cfg.batches:
        out_len = cfg.output_by_bs.get(bs, cfg.default_output)
        stages.append((f"warm-bs{bs}", bs, cfg.prompt_tokens, cfg.warmup_output, False))
        for r in range(1, cfg.rounds + 1):
            stages.append((f"bs{bs}-round{r}", bs, cfg.prompt_tokens, out_len, False))
    if cfg.enable_profile:
        for bs in cfg.batches:
            out_len = min(cfg.output_by_bs.get(bs, cfg.default_output), 2048)
            stages.append((f"bs{bs}-profile", bs, cfg.prompt_tokens, out_len, True))

    timeline: list[dict[str, Any]] = []
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        # Health gate
        for url in cfg.urls:
            async with session.get(f"{url}/health", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Unhealthy endpoint {url}: HTTP {resp.status}")
        for idx, (name, bs, prompt_len, out_len, cap) in enumerate(stages):
            res = await _run_stage(session, cfg, idx, name, bs, prompt_len, out_len, cap)
            if res is not None:
                timeline.append(res)

    payload = {
        "run": cfg.out_dir.name,
        "mode": cfg.mode,
        "model": cfg.model,
        "ranks": len(cfg.urls),
        "benchmark_exit": "0",
        "timeline": timeline,
    }
    save_json(cfg.out_dir / "results.json", payload)
    return payload
