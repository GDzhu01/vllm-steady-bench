"""[Role] Per-rank steady-state throughput measurement, filtering, and rolling audit.
[Invariants]
- Each rank records its own monotonic timestamp immediately on /metrics return.
- High-uncertainty snapshots (> max_uncertainty_s) are dropped before window selection.
- Head/tail trimming excludes ramp-in burst spikes and drain-out edges.
- Never silently mask missing windows: return status='no_full_window' explicitly.
[Timeouts & Locks] Pure in-memory computation; zero I/O or locks.
[Side-Effect Policy] Read-only pure functions.
"""

from __future__ import annotations

import statistics
from typing import Any


def is_full_batch(sample: dict[str, Any], batch: int) -> bool:
    """True when every rank has `batch` running requests and 0 waiting."""
    ranks = sample.get("ranks")
    if not ranks:
        return False
    return all(r[0] == batch and r[1] == 0 for r in ranks)


def sum_delta(begin: dict[str, Any], end: dict[str, Any], col: int) -> float:
    return sum(e[col] - b[col] for b, e in zip(begin["ranks"], end["ranks"]))


def select_clean_window(
    segments: list[list[dict[str, Any]]],
    *,
    max_uncertainty_s: float = 0.05,
    head_trim_s: float = 1.5,
    tail_trim_s: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any], bool, float, int, int] | None:
    """Pick longest contiguous full-batch segment, drop high-uncertainty snapshots,
    and trim `head_trim_s` from start and `tail_trim_s` from end."""
    if not segments:
        return None
    best_seg = max(segments, key=lambda seg: seg[-1]["time"] - seg[0]["time"])
    raw_full_s = best_seg[-1]["time"] - best_seg[0]["time"]
    clean = [s for s in best_seg if s.get("uncertainty_s", 0.0) <= max_uncertainty_s]
    dropped = len(best_seg) - len(clean)
    if len(clean) < 2:
        clean = best_seg

    t0 = clean[0]["time"] + head_trim_s
    t1 = clean[-1]["time"] - tail_trim_s
    trimmed = [s for s in clean if t0 <= s["time"] <= t1]
    if len(trimmed) >= 2 and sum_delta(trimmed[0], trimmed[-1], 2) > 0:
        return trimmed[0], trimmed[-1], True, raw_full_s, dropped, len(trimmed)
    if len(clean) >= 2 and sum_delta(clean[0], clean[-1], 2) > 0:
        return clean[0], clean[-1], False, raw_full_s, dropped, len(clean)
    return None


def compute_stage_summary(
    *,
    stage_name: str,
    batch: int,
    output_tokens: int,
    segments: list[list[dict[str, Any]]],
    profiled: bool = False,
    profile_ok: bool = False,
    max_uncertainty_s: float = 0.05,
    head_trim_s: float = 1.5,
    tail_trim_s: float = 0.5,
) -> dict[str, Any]:
    """Compute per-rank independent delta_tokens/delta_t summary with cross-checks."""
    num_ranks = len(segments[0][0]["ranks"]) if segments and segments[0] else 0
    picked = select_clean_window(
        segments,
        max_uncertainty_s=max_uncertainty_s,
        head_trim_s=head_trim_s,
        tail_trim_s=tail_trim_s,
    )
    if picked is None:
        return {
            "status": "no_full_window",
            "stage": stage_name,
            "bs_per_rank": batch,
            "output_tokens": output_tokens,
            "ranks": num_ranks,
            "profiled": profiled,
            "profile_ok": profile_ok,
        }

    begin, end, was_trimmed, raw_full_s, dropped_hi_unc, clean_samples = picked
    n_ranks = len(begin["ranks"])
    has_rank_times = "rank_times" in begin and "rank_times" in end and len(begin["rank_times"]) == n_ranks

    rank_rates: list[float] = []
    rank_dts: list[float] = []
    for idx in range(n_ranks):
        dt_r = (
            end["rank_times"][idx] - begin["rank_times"][idx]
            if has_rank_times
            else end["time"] - begin["time"]
        )
        dtok_r = end["ranks"][idx][2] - begin["ranks"][idx][2]
        rank_dts.append(dt_r)
        rank_rates.append(dtok_r / dt_r if dt_r > 0 else 0.0)

    total_tok_s = sum(rank_rates)
    per_npu_tok_s = total_tok_s / n_ranks if n_ranks else 0.0
    avg_dt = statistics.mean(rank_dts) if rank_dts else 0.0

    common_dt = end["time"] - begin["time"]
    gen_tokens = sum_delta(begin, end, 2)
    legacy_per_npu = (gen_tokens / common_dt / n_ranks) if (common_dt > 0 and n_ranks) else None

    drafts = sum_delta(begin, end, 3) if len(begin["ranks"][0]) > 3 else 0.0
    accepted = sum_delta(begin, end, 4) if len(begin["ranks"][0]) > 4 else 0.0
    drafted = sum_delta(begin, end, 5) if len(begin["ranks"][0]) > 5 else 0.0
    sorted_rates = sorted(rank_rates)

    return {
        "status": "completed",
        "stage": stage_name,
        "bs_per_rank": batch,
        "output_tokens": output_tokens,
        "ranks": n_ranks,
        "profiled": profiled,
        "profile_ok": profile_ok,
        "completed_requests": n_ranks * batch,
        "trimmed": was_trimmed,
        "raw_full_seconds": raw_full_s,
        "steady_seconds": avg_dt,
        "dropped_high_uncertainty_samples": dropped_hi_unc,
        "clean_window_samples": clean_samples,
        "generation_tokens": gen_tokens,
        "total_tok_s": total_tok_s,
        "per_npu_tok_s": per_npu_tok_s,
        "legacy_common_ts_per_npu_tok_s": legacy_per_npu,
        "rank_rate_min": sorted_rates[0],
        "rank_rate_median": statistics.median(sorted_rates),
        "rank_rate_max": sorted_rates[-1],
        "tokens_per_spec_step": (1.0 + accepted / drafts) if drafts > 0 else None,
        "draft_acceptance_rate": (accepted / drafted) if drafted > 0 else None,
    }


def extract_segments_from_rows(rows: list[dict[str, Any]], batch: int) -> list[list[dict[str, Any]]]:
    """Split a metrics.jsonl stream into contiguous full-batch segments."""
    segments: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for row in rows:
        if "ranks" in row and is_full_batch(row, batch):
            cur.append(row)
        else:
            if len(cur) >= 2:
                segments.append(cur)
            cur = []
    if len(cur) >= 2:
        segments.append(cur)
    return segments


def rolling_per_npu_rates(rows: list[dict[str, Any]], batch: int, stride: int = 5) -> list[float]:
    """Compute rolling per-NPU throughput across full-batch rows to expose ramp-in spikes."""
    full_rows = [r for r in rows if "ranks" in r and is_full_batch(r, batch)]
    rates: list[float] = []
    for i in range(0, len(full_rows) - stride, stride):
        b, e = full_rows[i], full_rows[i + stride]
        dt = e["time"] - b["time"]
        n_ranks = len(b["ranks"])
        if dt > 0 and n_ranks > 0:
            rates.append(round(sum_delta(b, e, 2) / dt / n_ranks, 2))
    return rates
