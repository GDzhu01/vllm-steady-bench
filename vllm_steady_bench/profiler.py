"""[Role] Ascend torch_npu.profiler SQLite analyzer (analysis.db + ascend_pytorch_profiler_0.db).
[Invariants]
- Read-only SQLite access; never mutates profiler databases.
- Returns explicit metrics (COMPUTE%, FREE%, steps, per-step kernel ms, Host->Device lead time).
[Timeouts & Locks] Local SQLite queries bounded by 5s busy_timeout.
[Side-Effect Policy] Read-only.
"""

from __future__ import annotations

import glob
import sqlite3
from pathlib import Path
from typing import Any


def analyze_ascend_profile_dir(profile_dir: str | Path) -> dict[str, Any]:
    """Analyze one `*_ascend_pt/ASCEND_PROFILER_OUTPUT` directory."""
    p = Path(profile_dir)
    if (p / "ASCEND_PROFILER_OUTPUT").is_dir():
        p = p / "ASCEND_PROFILER_OUTPUT"

    adb_path = p / "analysis.db"
    pdb_path = p / "ascend_pytorch_profiler_0.db"
    if not adb_path.is_file() or not pdb_path.is_file():
        raise FileNotFoundError(f"Missing analysis.db or ascend_pytorch_profiler_0.db under {p}")

    adb = sqlite3.connect(f"file:{adb_path}?mode=ro", uri=True, timeout=5.0)
    try:
        cols = [c[1] for c in adb.execute("PRAGMA table_info(StepTraceTime)")]
        row = dict(zip(cols, adb.execute("SELECT * FROM StepTraceTime").fetchone()))
    finally:
        adb.close()

    stage_ms = row["stage"] / 1e3
    comp_ms = row["computing"] / 1e3
    free_ms = row["free"] / 1e3

    con = sqlite3.connect(f"file:{pdb_path}?mode=ro", uri=True, timeout=5.0)
    try:
        n_steps = con.execute(
            "SELECT count(*) FROM CANN_API c JOIN STRING_IDS s ON c.name=s.id "
            "WHERE s.value='aclrtSynchronizeEvent'"
        ).fetchone()[0]
        step_ms = stage_ms / n_steps if n_steps else 0.0

        def op_ms(pattern: str) -> float:
            val = con.execute(
                "SELECT sum(t.endNs - t.startNs)/1e6 FROM TASK t "
                "JOIN COMPUTE_TASK_INFO c ON t.globalTaskId=c.globalTaskId "
                "JOIN STRING_IDS s ON c.name=s.id WHERE s.value LIKE ?",
                (pattern,),
            ).fetchone()[0] or 0.0
            return val / n_ranks_or_steps(n_steps)

        lead_ms = con.execute(
            "SELECT avg((t.startNs - c.startNs)/1e6) FROM CANN_API c "
            "JOIN STRING_IDS s ON c.name=s.id "
            "JOIN TASK t ON t.connectionId=c.connectionId "
            "WHERE s.value='aclmdlRIExecuteAsync'"
        ).fetchone()[0] or 0.0

        top_kernels = []
        for name, cnt, tot_ms in con.execute(
            "SELECT s.value, count(*), sum(t.endNs - t.startNs)/1e6 as tot_ms "
            "FROM TASK t JOIN COMPUTE_TASK_INFO c ON t.globalTaskId=c.globalTaskId "
            "JOIN STRING_IDS s ON c.name=s.id GROUP BY s.value ORDER BY tot_ms DESC LIMIT 8"
        ):
            top_kernels.append({
                "name": name,
                "count": cnt,
                "ms_per_step": round(tot_ms / n_steps, 3) if n_steps else 0.0,
            })

        return {
            "profile_dir": str(p),
            "stage_ms": round(stage_ms, 2),
            "compute_ms": round(comp_ms, 2),
            "free_ms": round(free_ms, 2),
            "compute_pct": round(comp_ms / stage_ms * 100.0, 2) if stage_ms else 0.0,
            "free_pct": round(free_ms / stage_ms * 100.0, 2) if stage_ms else 0.0,
            "steps": n_steps,
            "step_ms": round(step_ms, 2),
            "host_lead_ms": round(lead_ms, 2),
            "mega_moe_ms_per_step": round(op_ms("%mega_moe_impl%"), 3),
            "mega_mhc_ms_per_step": round(op_ms("%mega_mhc_kernel%"), 3),
            "sparse_attn_ms_per_step": round(op_ms("%sparse_attn_fw%"), 3),
            "top_kernels": top_kernels,
        }
    finally:
        con.close()


def n_ranks_or_steps(n: int) -> int:
    return n if n > 0 else 1


def scan_profile_root(root: str | Path) -> list[dict[str, Any]]:
    """Scan a directory containing `*_ascend_pt` profile subdirectories."""
    results = []
    for d in sorted(glob.glob(str(Path(root) / "*_ascend_pt"))):
        out = Path(d) / "ASCEND_PROFILER_OUTPUT"
        if (out / "analysis.db").is_file() and (out / "ascend_pytorch_profiler_0.db").is_file():
            item = analyze_ascend_profile_dir(out)
            item["name"] = Path(d).name
            results.append(item)
    return results
