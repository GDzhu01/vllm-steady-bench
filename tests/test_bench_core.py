import json
from pathlib import Path

from vllm_steady_bench.metrics import (
    compute_stage_summary,
    extract_segments_from_rows,
    rolling_per_npu_rates,
)
from vllm_steady_bench.reporter import (
    aggregate_run,
    render_html_report,
    render_markdown_comparison,
)


def _make_stream_with_ramp_spike(batch: int = 256, true_rate: float = 10000.0, n_ranks: int = 4):
    """Simulate a 16s full-batch window where the first 1s has a 2.2x ramp-in spike
    and high uncertainty_s=0.45s, followed by clean steady state at `true_rate`."""
    rows = []
    tokens = [0.0] * n_ranks
    t = 100.0
    for step in range(80):  # 0.2s per step -> 16s
        dt = 0.2
        t += dt
        rate = true_rate * 2.2 if step < 5 else true_rate
        unc = 0.45 if step == 0 else 0.01
        rank_times = [t + r * 0.002 for r in range(n_ranks)]
        for r in range(n_ranks):
            tokens[r] += rate * dt
        rows.append({
            "time": t,
            "uncertainty_s": unc,
            "rank_times": rank_times,
            "ranks": [[batch, 0, tokens[r], 100 + step, 225 + step * 2.25, 300 + step * 3, 0] for r in range(n_ranks)],
        })
    return rows


def test_trimming_removes_ramp_in_burst_spike():
    rows = _make_stream_with_ramp_spike(batch=256, true_rate=9850.0, n_ranks=4)
    segs = extract_segments_from_rows(rows, batch=256)
    summary = compute_stage_summary(
        stage_name="bs256-round1",
        batch=256,
        output_tokens=1024,
        segments=segs,
        max_uncertainty_s=0.05,
        head_trim_s=1.5,
        tail_trim_s=0.5,
    )
    assert summary["status"] == "completed"
    assert summary["trimmed"] is True
    assert summary["dropped_high_uncertainty_samples"] == 1
    assert abs(summary["per_npu_tok_s"] - 9850.0) < 5.0

    # Verify rolling audit exposes the first-second spike
    rolling = rolling_per_npu_rates(rows, batch=256, stride=5)
    assert rolling[0] > 18000.0
    assert abs(rolling[-1] - 9850.0) < 5.0


def test_per_rank_timestamp_handles_skewed_scrape_order():
    # Rank 0 scraped 0.1s earlier at end than start, Rank 1 scraped 0.1s later
    seg = [
        {"time": 10.0, "uncertainty_s": 0.01, "rank_times": [10.0, 10.0], "ranks": [[8, 0, 0.0], [8, 0, 0.0]]},
        {"time": 20.0, "uncertainty_s": 0.01, "rank_times": [19.9, 20.1], "ranks": [[8, 0, 9900.0], [8, 0, 10100.0]]},
    ]
    summary = compute_stage_summary(
        stage_name="bs8-round1", batch=8, output_tokens=1024, segments=[seg], head_trim_s=0.0, tail_trim_s=0.0
    )
    # True per-rank rate is 1000.0 for both ranks
    assert abs(summary["per_npu_tok_s"] - 1000.0) < 1e-6


def test_compare_markdown_and_html_report(tmp_path: Path):
    run_a = {
        "timeline": [
            {"status": "completed", "stage": "bs8-round1", "bs_per_rank": 8, "ranks": 64, "per_npu_tok_s": 2550.0, "steady_seconds": 12.0},
            {"status": "completed", "stage": "bs8-round2", "bs_per_rank": 8, "ranks": 64, "per_npu_tok_s": 2560.0, "steady_seconds": 12.0},
        ]
    }
    run_b = {
        "timeline": [
            {"status": "completed", "stage": "bs8-round1", "bs_per_rank": 8, "ranks": 64, "per_npu_tok_s": 2540.0, "steady_seconds": 12.0},
            {"status": "completed", "stage": "bs8-round2", "bs_per_rank": 8, "ranks": 64, "per_npu_tok_s": 2530.0, "steady_seconds": 12.0},
        ]
    }
    series = [("W4A4", aggregate_run(run_a)), ("W4A8", aggregate_run(run_b))]
    md = render_markdown_comparison(series, metric="best", ref_name="DeepInfer", ref_values={8: 2660})
    assert "2,560.00" in md and "2,540.00" in md and "DeepInfer" in md
    html = render_html_report("Demo", series, ref_name="DeepInfer", ref_values={8: 2660})
    assert "<svg" in html and "W4A4" in html and "W4A8" in html


def test_virtual_kv_and_mock_kv_payloads():
    from vllm_steady_bench.runner import build_payload

    p_std = json.loads(build_payload(
        model="m", stage_id=1, slot=2, max_batch=8, prompt_tokens=16, prefix_tokens=8, output_tokens=32, mode="standard"
    ))
    assert "kv_transfer_params" not in p_std

    p_mock = json.loads(build_payload(
        model="m", stage_id=1, slot=2, max_batch=8, prompt_tokens=16, prefix_tokens=8, output_tokens=32, mode="mock-kv"
    ))
    assert p_mock["kv_transfer_params"]["do_remote_prefill"] is True
    assert p_mock["kv_transfer_params"]["remote_request_id"] == "mock-local-10"

    p_virt = json.loads(build_payload(
        model="m", stage_id=1, slot=2, max_batch=8, prompt_tokens=16, prefix_tokens=8, output_tokens=32, mode="virtual-kv"
    ))
    kv = p_virt["kv_transfer_params"]
    assert kv["do_remote_prefill"] is True
    assert kv["do_virtual"] is True
    assert kv["remote_num_prompt_tokens"] == 16
    assert kv["remote_block_ids"] == [[0]]
    assert kv["remote_request_id"] == "virtual-bench-10"
