"""[Role] CLI entry point for vllm-steady-bench (run / analyze / compare / profile-summary).
[Invariants]
- Non-zero exit code on any invalid input or failed benchmark stage.
- All outputs are deterministic JSON, Markdown, or self-contained HTML.
[Timeouts & Locks] Delegates network timeouts to runner.py and SQLite timeouts to profiler.py.
[Side-Effect Policy] Writes only to user-specified --out / --html / --markdown paths.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .metrics import compute_stage_summary, extract_segments_from_rows, rolling_per_npu_rates
from .profiler import scan_profile_root
from .reporter import aggregate_run, render_html_report, render_markdown_comparison


def _parse_bs_map(spec: str | None) -> dict[int, int]:
    if not spec:
        return {}
    out: dict[int, int] = {}
    for item in spec.split(","):
        k, v = item.split(":")
        out[int(k.strip())] = int(v.strip())
    return out


def _cmd_run(args: argparse.Namespace) -> int:
    from .runner import BenchConfig, run_benchmark

    urls = [u.strip().rstrip("/") for u in args.urls.split(",") if u.strip()]
    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    cfg = BenchConfig(
        urls=urls,
        model=args.model,
        out_dir=Path(args.out),
        batches=batches,
        rounds=args.rounds,
        prompt_tokens=args.prompt_tokens,
        prefix_tokens=args.prefix_tokens,
        output_by_bs=_parse_bs_map(args.output_by_bs),
        default_output=args.default_output,
        warmup_output=args.warmup_output,
        mode=args.mode,
        max_uncertainty_s=args.max_uncertainty,
        head_trim_s=args.head_trim,
        tail_trim_s=args.tail_trim,
        enable_profile=args.profile,
    )
    res = asyncio.run(run_benchmark(cfg))
    agg = aggregate_run(res)
    md = render_markdown_comparison([(cfg.out_dir.name, agg)], metric="best")
    (cfg.out_dir / "summary.md").write_text(md, encoding="utf-8")
    html = render_html_report(f"vLLM Steady Bench — {cfg.out_dir.name}", [(cfg.out_dir.name, agg)])
    (cfg.out_dir / "report.html").write_text(html, encoding="utf-8")
    print(md)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.metrics_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    segs = extract_segments_from_rows(rows, args.batch)
    summary = compute_stage_summary(
        stage_name=Path(args.metrics_jsonl).parent.name,
        batch=args.batch,
        output_tokens=args.output_tokens,
        segments=segs,
        max_uncertainty_s=args.max_uncertainty,
        head_trim_s=args.head_trim,
        tail_trim_s=args.tail_trim,
    )
    summary["rolling_per_npu_rates"] = rolling_per_npu_rates(rows, args.batch)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    series = []
    for item in args.run:
        label, path = item.split("=", 1)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        series.append((label, aggregate_run(data)))

    ref_name = None
    ref_vals = None
    if args.ref:
        ref_doc = json.loads(Path(args.ref).read_text(encoding="utf-8"))
        ref_name = ref_doc["name"]
        ref_vals = {int(k): float(v) for k, v in ref_doc["per_npu_tok_s"].items()}

    md = render_markdown_comparison(series, metric=args.metric, ref_name=ref_name, ref_values=ref_vals)
    print(md)
    if args.markdown:
        Path(args.markdown).write_text(md, encoding="utf-8")
    if args.html:
        html = render_html_report(args.title, series, ref_name=ref_name, ref_values=ref_vals)
        Path(args.html).write_text(html, encoding="utf-8")
        print(f"Wrote interactive HTML report to {args.html}")
    return 0


def _cmd_profile_summary(args: argparse.Namespace) -> int:
    items = scan_profile_root(args.profile_root)
    print(json.dumps(items, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vllm-steady-bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run steady-state Decode benchmark against a vLLM service")
    p_run.add_argument("--urls", required=True, help="Comma-separated vLLM base URLs (e.g. http://127.0.0.1:8000)")
    p_run.add_argument("--model", required=True, help="Served model name")
    p_run.add_argument("--out", required=True, help="Output directory")
    p_run.add_argument("--batches", default="8,16,32,64,128,256")
    p_run.add_argument("--rounds", type=int, default=3)
    p_run.add_argument("--prompt-tokens", type=int, default=4096)
    p_run.add_argument("--prefix-tokens", type=int, default=3072)
    p_run.add_argument("--output-by-bs", default="8:5120,16:4096,32:3072,64:2048,128:1280,256:1024")
    p_run.add_argument("--default-output", type=int, default=1024)
    p_run.add_argument("--warmup-output", type=int, default=128)
    p_run.add_argument("--mode", choices=("standard", "mock-kv", "virtual-kv"), default="standard")
    p_run.add_argument("--max-uncertainty", type=float, default=0.05)
    p_run.add_argument("--head-trim", type=float, default=1.5)
    p_run.add_argument("--tail-trim", type=float, default=0.5)
    p_run.add_argument("--profile", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_an = sub.add_parser("analyze", help="Re-analyze a metrics.jsonl file with trimming & rolling audit")
    p_an.add_argument("metrics_jsonl")
    p_an.add_argument("--batch", type=int, required=True)
    p_an.add_argument("--output-tokens", type=int, default=1024)
    p_an.add_argument("--max-uncertainty", type=float, default=0.05)
    p_an.add_argument("--head-trim", type=float, default=1.5)
    p_an.add_argument("--tail-trim", type=float, default=0.5)
    p_an.set_defaults(func=_cmd_analyze)

    p_cmp = sub.add_parser("compare", help="Compare multiple results.json runs and generate Markdown/HTML report")
    p_cmp.add_argument("--run", action="append", required=True, help="Label=path/to/results.json (repeatable)")
    p_cmp.add_argument("--ref", help="Optional reference JSON ({name, per_npu_tok_s})")
    p_cmp.add_argument("--metric", choices=("best", "mean", "r23_mean"), default="best")
    p_cmp.add_argument("--title", default="vLLM Steady-State Decode Benchmark Comparison")
    p_cmp.add_argument("--markdown", help="Optional output Markdown path")
    p_cmp.add_argument("--html", help="Optional output standalone HTML path")
    p_cmp.set_defaults(func=_cmd_compare)

    p_prof = sub.add_parser("profile-summary", help="Summarize Ascend torch_npu.profiler SQLite DBs")
    p_prof.add_argument("profile_root", help="Directory containing *_ascend_pt trace folders")
    p_prof.set_defaults(func=_cmd_profile_summary)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
