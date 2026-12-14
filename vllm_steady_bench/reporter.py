"""[Role] Markdown table & standalone interactive HTML report generator for vllm-steady-bench.
[Invariants]
- Supports single-run summary and multi-run A/B comparison (e.g., W4A4 vs W4A8 vs reference).
- Interactive HTML is 100% self-contained (zero external CDN dependency) with Best / Mean toggle.
[Timeouts & Locks] Local file writes only.
[Side-Effect Policy] Writes requested Markdown/HTML output files only.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any


def aggregate_run(results_json: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Aggregate per-BS stats (mean, best, cv, rounds, steady_seconds, acc) from results.json."""
    by_bs: dict[int, list[dict[str, Any]]] = {}
    for row in results_json.get("timeline", []):
        st = row.get("stage", "")
        if row.get("status") != "completed" or "round" not in st:
            continue
        by_bs.setdefault(int(row["bs_per_rank"]), []).append(row)

    agg: dict[int, dict[str, Any]] = {}
    for bs, rows in sorted(by_bs.items()):
        vals = [r["per_npu_tok_s"] for r in rows]
        mean_v = statistics.mean(vals)
        best_v = max(vals)
        best_idx = vals.index(best_v) + 1
        cv_pct = (statistics.stdev(vals) / mean_v * 100.0) if len(vals) >= 2 and mean_v > 0 else 0.0
        r23_v = statistics.mean(vals[1:]) if len(vals) >= 3 else mean_v
        accs = [r["tokens_per_spec_step"] for r in rows if r.get("tokens_per_spec_step")]
        agg[bs] = {
            "bs": bs,
            "ranks": rows[0].get("ranks", 1),
            "rounds": vals,
            "mean": mean_v,
            "best": best_v,
            "best_round": best_idx,
            "r23_mean": r23_v,
            "cv_pct": cv_pct,
            "steady_seconds": statistics.mean(r.get("steady_seconds", 0.0) for r in rows),
            "acc": statistics.mean(accs) if accs else 1.0,
        }
    return agg


def render_markdown_comparison(
    series: list[tuple[str, dict[int, dict[str, Any]]]],
    *,
    metric: str = "best",
    ref_name: str | None = None,
    ref_values: dict[int, float] | None = None,
) -> str:
    """Render a clean GitHub-Flavored Markdown comparison table."""
    all_bs = sorted({bs for _, data in series for bs in data})
    header = ["每卡 BS"] + [f"{name} ({metric})" for name, _ in series]
    if ref_name and ref_values:
        header.append(ref_name)
    if len(series) >= 2:
        header.append(f"{series[0][0]} vs {series[1][0]}")
    if ref_name and ref_values:
        for name, _ in series:
            header.append(f"{name} vs {ref_name}")

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---:"] * len(header)) + " |",
    ]
    for bs in all_bs:
        cells = [f"**{bs}**"]
        vals = []
        for _, data in series:
            if bs in data:
                v = data[bs][metric]
                vals.append(v)
                suffix = f" (`R{data[bs]['best_round']}`)" if metric == "best" else f" (`CV {data[bs]['cv_pct']:.2f}%`)"
                cells.append(f"**{v:,.2f}**{suffix}")
            else:
                vals.append(None)
                cells.append("—")
        if ref_name and ref_values:
            rv = ref_values.get(bs)
            cells.append(f"{rv:,.0f}" if rv is not None else "—")
        if len(series) >= 2:
            if vals[0] and vals[1]:
                cells.append(f"**{(vals[0] / vals[1] - 1) * 100:+.2f}%**")
            else:
                cells.append("—")
        if ref_name and ref_values:
            rv = ref_values.get(bs)
            for v in vals:
                cells.append(f"{(v / rv - 1) * 100:+.2f}%" if (v and rv) else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_html_report(
    title: str,
    series: list[tuple[str, dict[int, dict[str, Any]]]],
    *,
    ref_name: str | None = None,
    ref_values: dict[int, float] | None = None,
) -> str:
    """Render a standalone, zero-CDN interactive SVG + HTML benchmark report."""
    all_bs = sorted({bs for _, data in series for bs in data})
    colors = ["#2563eb", "#0d9488", "#ea580c", "#7c3aed"]
    payload = {
        "batches": all_bs,
        "series": [
            {
                "name": name,
                "color": colors[i % len(colors)],
                "points": {
                    str(bs): {
                        "best": round(data[bs]["best"], 2),
                        "mean": round(data[bs]["mean"], 2),
                        "r23_mean": round(data[bs]["r23_mean"], 2),
                        "cv": round(data[bs]["cv_pct"], 2),
                        "rounds": [round(x, 2) for x in data[bs]["rounds"]],
                    }
                    for bs in all_bs
                    if bs in data
                },
            }
            for i, (name, data) in enumerate(series)
        ],
        "ref": {"name": ref_name, "values": {str(k): v for k, v in (ref_values or {}).items()}}
        if ref_name and ref_values
        else None,
    }
    data_json = json.dumps(payload, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{title}</title>
<style>
  :root {{ --bg:#ffffff; --card:#f8fafc; --border:#e2e8f0; --fg:#0f172a; --muted:#64748b; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --fg:#f1f5f9; --muted:#94a3b8; }}
  }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font-family:system-ui,-apple-system,sans-serif; }}
  .wrap {{ max-width:980px; margin:0 auto; }}
  .head {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:16px; }}
  h1 {{ font-size:20px; margin:0; }}
  .tabs {{ display:flex; gap:6px; background:var(--card); padding:4px; border-radius:8px; border:1px solid var(--border); }}
  .tab {{ border:none; background:transparent; color:var(--muted); padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px; font-weight:600; }}
  .tab.active {{ background:#2563eb; color:#fff; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:16px; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:16px; font-size:13px; margin-bottom:8px; }}
  .dot {{ width:10px; height:10px; border-radius:50%; display:inline-block; margin-right:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:right; }}
  th:first-child,td:first-child {{ text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  .pos {{ color:#10b981; font-weight:600; }}
  .neg {{ color:#ef4444; font-weight:600; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <h1>{title}</h1>
    <div class="tabs">
      <button class="tab active" onclick="setMode('best', this)">最高轮 (Best)</button>
      <button class="tab" onclick="setMode('mean', this)">三轮均值 (Mean)</button>
      <button class="tab" onclick="setMode('r23_mean', this)">稳态 R2/R3 均值</button>
    </div>
  </div>
  <div class="card">
    <div class="legend" id="legend"></div>
    <svg id="chart" viewBox="0 0 880 340" style="width:100%;height:auto;"></svg>
  </div>
  <div class="card">
    <table id="tbl"></table>
  </div>
</div>
<script>
const DATA = {data_json};
let mode = 'best';

function setMode(m, btn) {{
  mode = m;
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  render();
}}

function render() {{
  const bsList = DATA.batches;
  const W = 880, H = 340, padL = 64, padR = 24, padT = 20, padB = 42;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  let maxY = 0;
  DATA.series.forEach(s => bsList.forEach(b => {{ const p = s.points[b]; if (p && p[mode] > maxY) maxY = p[mode]; }}));
  if (DATA.ref) bsList.forEach(b => {{ const v = DATA.ref.values[b]; if (v && v > maxY) maxY = v; }});
  maxY = Math.ceil(maxY / 2000) * 2000 || 12000;

  const xOf = i => padL + (bsList.length === 1 ? plotW / 2 : (i / (bsList.length - 1)) * plotW);
  const yOf = v => padT + plotH - (v / maxY) * plotH;

  let svg = '';
  for (let g = 0; g <= 5; g++) {{
    const val = (maxY / 5) * g, y = yOf(val);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="currentColor" stroke-opacity="0.12" />`;
    svg += `<text x="${{padL-8}}" y="${{y+4}}" text-anchor="end" font-size="11" fill="currentColor" opacity="0.65">${{val.toLocaleString()}}</text>`;
  }}
  bsList.forEach((b, i) => {{
    svg += `<text x="${{xOf(i)}}" y="${{H-14}}" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.8">BS ${{b}}</text>`;
  }});

  if (DATA.ref) {{
    const pts = bsList.map((b, i) => DATA.ref.values[b] != null ? `${{xOf(i)}},${{yOf(DATA.ref.values[b])}}` : null).filter(Boolean);
    svg += `<polyline fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="6,4" points="${{pts.join(' ')}}" />`;
    bsList.forEach((b, i) => {{
      const v = DATA.ref.values[b];
      if (v != null) svg += `<circle cx="${{xOf(i)}}" cy="${{yOf(v)}}" r="3.5" fill="#94a3b8"><title>${{DATA.ref.name}} BS ${{b}}: ${{v}}</title></circle>`;
    }});
  }}

  DATA.series.forEach(s => {{
    const pts = bsList.map((b, i) => s.points[b] ? `${{xOf(i)}},${{yOf(s.points[b][mode])}}` : null).filter(Boolean);
    svg += `<polyline fill="none" stroke="${{s.color}}" stroke-width="2.6" points="${{pts.join(' ')}}" />`;
    bsList.forEach((b, i) => {{
      const p = s.points[b];
      if (!p) return;
      const cx = xOf(i), cy = yOf(p[mode]);
      svg += `<circle cx="${{cx}}" cy="${{cy}}" r="4.5" fill="${{s.color}}"><title>${{s.name}} BS ${{b}}: ${{p[mode]}} tok/s/NPU (CV ${{p.cv}}%, rounds: ${{p.rounds.join(' / ')}})</title></circle>`;
    }});
  }});
  document.getElementById('chart').innerHTML = svg;

  let leg = DATA.series.map(s => `<span><span class="dot" style="background:${{s.color}}"></span>${{s.name}}</span>`).join('');
  if (DATA.ref) leg += `<span><span class="dot" style="background:#94a3b8"></span>${{DATA.ref.name}} (dashed)</span>`;
  document.getElementById('legend').innerHTML = leg;

  let th = '<tr><th>BS</th>' + DATA.series.map(s => `<th>${{s.name}}</th>`).join('');
  if (DATA.ref) th += `<th>${{DATA.ref.name}}</th>`;
  if (DATA.series.length >= 2) th += `<th>${{DATA.series[0].name}} vs ${{DATA.series[1].name}}</th>`;
  th += '</tr>';
  let rows = bsList.map(b => {{
    let tds = `<td><strong>BS ${{b}}</strong></td>`;
    const vals = DATA.series.map(s => s.points[b] ? s.points[b][mode] : null);
    DATA.series.forEach((s, idx) => {{
      const p = s.points[b];
      tds += p ? `<td><strong>${{p[mode].toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}})}}</strong> <span style="opacity:.6;font-size:11px">(CV ${{p.cv}}%)</span></td>` : '<td>—</td>';
    }});
    if (DATA.ref) {{
      const rv = DATA.ref.values[b];
      tds += `<td>${{rv != null ? rv.toLocaleString() : '—'}}</td>`;
    }}
    if (DATA.series.length >= 2) {{
      if (vals[0] && vals[1]) {{
        const pct = ((vals[0] / vals[1] - 1) * 100);
        tds += `<td class="${{pct >= 0 ? 'pos' : 'neg'}}">${{pct >= 0 ? '+' : ''}}${{pct.toFixed(2)}}%</td>`;
      }} else tds += '<td>—</td>';
    }}
    return `<tr>${{tds}}</tr>`;
  }}).join('');
  document.getElementById('tbl').innerHTML = `<thead>${{th}}</thead><tbody>${{rows}}</tbody>`;
}}
render();
</script>
</body>
</html>
"""
