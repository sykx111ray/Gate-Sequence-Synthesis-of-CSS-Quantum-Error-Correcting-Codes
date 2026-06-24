"""
实验一：Tie-Rate 统计

验证核心论断："MinDeg 将 pivot 自由度压缩到 tie-breaking"。

对全部 6 个 CSS 码，在 MinDeg 消元过程中逐步记录：
  - 该步是否存在 tie（多个同 MinDeg 候选列）
  - tie 数量和大小分布
  - Step 0 vs Step 1+ 的 tie 率分别统计

不执行路由（只追踪矩阵状态），速度很快。

用法:
  python evaluate_tie_rate.py --all
  python evaluate_tie_rate.py --code 25_1_5_Rotated_Surface_Logical_0
  python evaluate_tie_rate.py --code 72_12_6_BB_Code --topology bb-torus:6,6 --runs 100
"""

import argparse
import itertools
import json
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np

from quantum_mcts import get_grid_edges, split_css_stabilizers
from quantum_registry import QuantumCodeRegistry


# ============================================================================
# Topology helpers (mirrors pivot_solver.py / causal_chain.py logic)
# ============================================================================

def get_bb_torus_edges(l, m):
    num_sites = l * m
    edges = []
    for i in range(l):
        for j in range(m):
            a_idx = i * m + j
            b_idx = num_sites + i * m + j
            edges.append((a_idx, b_idx))
            i_next = (i + 1) % l
            edges.append((a_idx, i_next * m + j))
            edges.append((b_idx, num_sites + i_next * m + j))
            j_next = (j + 1) % m
            edges.append((a_idx, i * m + j_next))
            edges.append((b_idx, num_sites + i * m + j_next))
    return edges


def get_topology(code_name, num_qubits):
    name = code_name.lower()
    if "rotated_surface" in name or "surface" in name:
        d = int(np.sqrt(num_qubits))
        return get_grid_edges(d), f"grid({d}x{d})"
    if "bb_code" in name:
        if num_qubits == 72:
            return get_bb_torus_edges(6, 6), "bb-torus(6x6)"
        elif num_qubits == 90:
            return get_bb_torus_edges(3, 15), "bb-torus(3x15)"
        elif num_qubits == 108:
            return get_bb_torus_edges(6, 9), "bb-torus(6x9)"
        elif num_qubits == 144:
            return get_bb_torus_edges(6, 12), "bb-torus(6x12)"
        elif num_qubits == 288:
            return get_bb_torus_edges(12, 12), "bb-torus(12x12)"
        half = num_qubits // 2
        d = int(np.sqrt(half))
        if d * d == half:
            return get_bb_torus_edges(d, d), f"bb-torus({d}x{d})"
        return get_bb_torus_edges(half, 1), f"bb-torus({half}x1)"
    if "gross_code" in name:
        return get_bb_torus_edges(6, 12), "bb-torus(6x12)"
    edges = list(itertools.combinations(range(num_qubits), 2))
    return edges, "all-to-all"


def parse_topology_spec(spec, num_qubits):
    if spec is None:
        return None, None
    spec = spec.strip().lower()
    if spec.startswith("grid:"):
        d = int(spec.split(":")[1])
        return get_grid_edges(d), f"grid({d}x{d})"
    if spec.startswith("bb-torus:"):
        parts = spec.split(":")[1].split(",")
        l, m = int(parts[0]), int(parts[1])
        return get_bb_torus_edges(l, m), f"bb-torus({l}x{m})"
    if spec == "all-to-all":
        edges = list(itertools.combinations(range(num_qubits), 2))
        return edges, "all-to-all"
    return None, None


# ============================================================================
# MinDeg elimination with tie tracking (no routing — matrix state only)
# ============================================================================

def solve_mindeg_tie_track(matrix, seed=0):
    """Run MinDeg Gauss elimination, recording tie info at each step.

    Does NOT route CNOTs — purely tracks matrix state changes.
    Uses random tie-breaking to sample realistic paths.

    Returns:
        steps (list[dict]) or None on failure.
    """
    random.seed(seed)
    np.random.seed(seed)
    m = matrix.copy()
    rows, cols = m.shape
    used = set()
    pivoted_rows = set()
    steps = []

    for row in range(rows):
        if not np.any(m[row]):
            continue
        avail = [c for c in range(cols) if m[row, c] == 1 and c not in used]

        if not avail:
            nz_cols = set(np.where(m[row] == 1)[0])
            if nz_cols.issubset(used):
                continue  # dependent row
            return None

        # Compute MinDeg
        col_weights = {c: int(np.sum(m[:, c])) for c in avail}
        min_w = min(col_weights.values())
        ties = sorted([c for c, w in col_weights.items() if w == min_w])

        # Random tie-breaking to sample realistic path distribution
        pc = random.choice(ties)

        steps.append({
            "step": len(steps),
            "row": row,
            "n_available": len(avail),
            "n_ties": len(ties),
            "tie_size": len(ties),
            "col_deg": min_w,
            "pivot_col": pc,
            "has_tie": len(ties) > 1,
            "tie_candidates": ties if len(ties) > 1 else [],
        })

        used.add(pc)
        pivoted_rows.add(row)
        for t in [c for c in range(cols) if c != pc and m[row, c] == 1]:
            m[:, t] ^= m[:, pc]

    # Verify
    for r in range(rows):
        if r not in pivoted_rows:
            continue
        if len(np.where(m[r] == 1)[0]) != 1:
            return None
    return steps


# ============================================================================
# Analysis
# ============================================================================

def analyze_tie_rate(code_name, n_runs=100, topology_spec=None):
    """Run tie-rate analysis on one code."""
    config = QuantumCodeRegistry.get_code(code_name)
    x_stabs, _ = split_css_stabilizers(config["stabs"])

    all_qubits = set()
    for s in x_stabs:
        for p in s.split("*"):
            all_qubits.add(int(p.strip()[1:]))
    n_qubits = max(all_qubits) + 1

    if topology_spec:
        topo, topo_name = parse_topology_spec(topology_spec, n_qubits)
    else:
        topo, topo_name = get_topology(code_name, n_qubits)

    init = np.zeros((len(x_stabs), n_qubits), dtype=int)
    for i, s in enumerate(x_stabs):
        for p in s.split("*"):
            init[i, int(p.strip()[1:])] = 1

    # Collect tie stats
    all_step0_ties = 0
    all_step1plus_ties = 0
    all_step0_total = 0
    all_step1plus_total = 0
    total_tie_steps = 0
    total_steps = 0
    tie_size_counter = Counter()   # tie_size -> count, only when has_tie
    per_run_steps = []
    per_run_ties = []

    for run_i in range(n_runs):
        steps = solve_mindeg_tie_track(init.copy(), seed=run_i)
        if steps is None:
            continue

        n_steps = len(steps)
        n_ties = sum(1 for s in steps if s["has_tie"])
        per_run_steps.append(n_steps)
        per_run_ties.append(n_ties)
        total_steps += n_steps
        total_tie_steps += n_ties

        for i, s in enumerate(steps):
            if s["has_tie"]:
                tie_size_counter[s["tie_size"]] += 1
                if i == 0:
                    all_step0_ties += 1
                else:
                    all_step1plus_ties += 1
            if i == 0:
                all_step0_total += 1
            else:
                all_step1plus_total += 1

    n_successful = len(per_run_steps)
    if n_successful == 0:
        return {"code": code_name, "error": "No successful runs"}

    tie_rate = total_tie_steps / max(total_steps, 1)
    step0_tie_rate = all_step0_ties / max(all_step0_total, 1)
    step1plus_tie_rate = all_step1plus_ties / max(all_step1plus_total, 1)
    avg_steps_per_run = np.mean(per_run_steps)
    avg_ties_per_run = np.mean(per_run_ties)

    # How many runs had Step 0 ties
    step0_always_tie = all_step0_ties == n_successful

    return {
        "code": code_name,
        "topology": topo_name,
        "n_qubits": n_qubits,
        "n_x_stabs": len(x_stabs),
        "n_runs": n_runs,
        "n_successful_runs": n_successful,
        "total_steps": total_steps,
        "total_tie_steps": total_tie_steps,
        "tie_rate": round(tie_rate, 4),
        "tie_rate_pct": round(tie_rate * 100, 2),
        "step0_tie_rate": round(step0_tie_rate, 4),
        "step0_tie_rate_pct": round(step0_tie_rate * 100, 2),
        "step1plus_tie_rate": round(step1plus_tie_rate, 4),
        "step1plus_tie_rate_pct": round(step1plus_tie_rate * 100, 2),
        "step0_always_tie": step0_always_tie,
        "avg_steps_per_run": round(avg_steps_per_run, 1),
        "avg_tie_steps_per_run": round(avg_ties_per_run, 1),
        "tie_size_distribution": dict(
            sorted(tie_size_counter.items())),
        "per_run_steps_mean": round(float(avg_steps_per_run), 1),
        "per_run_steps_std": round(float(np.std(per_run_steps)), 1),
        "per_run_ties_mean": round(float(avg_ties_per_run), 1),
        "per_run_ties_std": round(float(np.std(per_run_ties)), 1),
    }


# ============================================================================
# Output
# ============================================================================

JUDGMENT_THRESHOLDS = [
    (0.05, "自由度基本闭合 — MinDeg 确实将选择空间压缩到极小"),
    (0.20, "自由度部分闭合 — 有剩余优化空间但不大"),
    (0.30, "自由度仍然存在 — tie 步较多"),
    (float("inf"), "自由度巨大 — '只剩 tie-breaking' 说法不成立"),
]


def get_judgment(tie_rate):
    for threshold, msg in JUDGMENT_THRESHOLDS:
        if tie_rate < threshold:
            return msg
    return JUDGMENT_THRESHOLDS[-1][1]


def print_code_report(result):
    """Pretty-print single-code tie-rate analysis."""
    code = result["code"]
    print(f"\n{'='*70}")
    print(f"TIE-RATE ANALYSIS: {code}")
    print(f"{'='*70}")
    print(f"  Runs: {result['n_successful_runs']}/{result['n_runs']} successful")
    print(f"  Topology: {result['topology']}  "
          f"  Qubits: {result['n_qubits']}  "
          f"  X-stabs: {result['n_x_stabs']}")
    print()

    # Per-run stats
    print(f"  Per-run steps:    {result['per_run_steps_mean']:.1f} +/- {result['per_run_steps_std']:.1f}")
    print(f"  Per-run tie steps: {result['per_run_ties_mean']:.1f} +/- {result['per_run_ties_std']:.1f}")
    print()

    # Tie rates
    tr = result["tie_rate_pct"]
    s0 = result["step0_tie_rate_pct"]
    s1 = result["step1plus_tie_rate_pct"]
    print(f"  Overall tie rate:                {tr:.1f}%  "
          f"({result['total_tie_steps']}/{result['total_steps']} steps)")
    print(f"  Step 0 tie rate:                 {s0:.1f}%  "
          f"({'ALWAYS tied' if result['step0_always_tie'] else 'sometimes tied'})")
    print(f"  Step 1+ tie rate:                {s1:.1f}%")
    print()

    # Tie size distribution
    tsd = result.get("tie_size_distribution", {})
    if tsd:
        print(f"  Tie size distribution (when tie exists):")
        max_count = max(tsd.values())
        for size, count in tsd.items():
            bar = "█" * int(20 * count / max_count)
            print(f"    size={size}: {count:>5d}  {bar}")
    else:
        print(f"  No ties found in any step.")

    # Judgment
    print(f"\n  >> Judgment: {get_judgment(result['tie_rate'])}")
    print()


def print_summary_table(results):
    """Cross-code comparison table."""
    print(f"\n{'='*100}")
    print(f"CROSS-CODE TIE-RATE SUMMARY")
    print(f"{'='*100}")
    print(f"\n{'Code':<35} {'Topo':<16} {'Runs':<6} "
          f"{'Steps/run':>9} {'Ties/run':>9} "
          f"{'TieRate':>7} {'Step0%':>7} {'Step1+%':>8}  "
          f"{'Verdict'}")
    print(f"{'-'*100}")

    order = [
        "7_1_3_Steane_Code",
        "9_1_3_Rotated_Surface_Logical_0",
        "15_1_3_Reed_Muller_Code",
        "25_1_5_Rotated_Surface_Logical_0",
        "72_12_6_BB_Code",
        "144_12_12_Gross_Code",
    ]

    for code_name in order:
        if code_name not in results:
            continue
        r = results[code_name]
        if "error" in r:
            print(f"  {code_name:<33} ERROR: {r['error']}")
            continue

        tr = r["tie_rate_pct"]
        if tr < 5:
            verdict_char = "closed"
        elif tr < 30:
            verdict_char = "partial"
        else:
            verdict_char = "OPEN"

        print(f"  {code_name:<33} {r['topology']:<16} {r['n_successful_runs']:<6} "
              f"{r['per_run_steps_mean']:>8.1f}  {r['per_run_ties_mean']:>8.1f}  "
              f"{r['tie_rate_pct']:>6.1f}%  {r['step0_tie_rate_pct']:>6.1f}%  "
              f"{r['step1plus_tie_rate_pct']:>7.1f}%   "
              f"{verdict_char}")

    print(f"{'-'*100}")
    print()


# ============================================================================
# Main
# ============================================================================

ALL_CODES = [
    "7_1_3_Steane_Code",
    "9_1_3_Rotated_Surface_Logical_0",
    "15_1_3_Reed_Muller_Code",
    "15_7_3_Hamming_Code",
    "25_1_5_Rotated_Surface_Logical_0",
    "72_12_6_BB_Code",
    "90_10_10_BB_Code",
    "108_12_6_BB_Code",
    "144_12_12_Gross_Code",
    "288_12_12_BB_Code",
]

CODE_TOPOLOGY_OVERRIDES = {
    "72_12_6_BB_Code": "bb-torus:6,6",
    "90_10_10_BB_Code": "bb-torus:3,15",
    "108_12_6_BB_Code": "bb-torus:6,9",
    "144_12_12_Gross_Code": "bb-torus:6,12",
    "288_12_12_BB_Code": "bb-torus:12,12",
}


def main():
    parser = argparse.ArgumentParser(
        description="Tie-rate analysis for CSS code MinDeg pivot selection")
    parser.add_argument("--code", type=str, help="Single code name")
    parser.add_argument("--all", action="store_true",
                        help="Run on all 6 codes")
    parser.add_argument("--runs", type=int, default=100,
                        help="Number of MinDeg runs per code (default: 100)")
    parser.add_argument("--topology", type=str, default=None,
                        help="Topology override: grid:N, bb-torus:L,M, all-to-all")
    parser.add_argument("--output", type=str, default="evaluate_results",
                        help="Output directory (default: evaluate_results)")
    parser.add_argument("--list", action="store_true",
                        help="List supported codes")
    args = parser.parse_args()

    if args.list:
        print("Supported codes:")
        for i, c in enumerate(ALL_CODES):
            topo = CODE_TOPOLOGY_OVERRIDES.get(c, "auto-detect")
            print(f"  {i+1}. {c}  (topology: {topo})")
        return

    os.makedirs(args.output, exist_ok=True)

    if args.all:
        all_results = {}
        for i, code_name in enumerate(ALL_CODES):
            topo_override = CODE_TOPOLOGY_OVERRIDES.get(code_name)
            print(f"\n[{i+1}/{len(ALL_CODES)}] {code_name} ...", end=" ", flush=True)
            result = analyze_tie_rate(code_name, n_runs=args.runs,
                                      topology_spec=topo_override)
            all_results[code_name] = result
            if "error" in result:
                print(f"FAILED: {result['error']}")
            else:
                print(f"OK ({result['n_successful_runs']} runs, "
                      f"tie_rate={result['tie_rate_pct']:.1f}%)")

            # Save individual
            safe_name = code_name.replace("/", "_")
            fpath = os.path.join(args.output, f"tierate_{safe_name}.json")
            with open(fpath, "w") as f:
                json.dump(result, f, indent=2)

        # Save summary
        summary_path = os.path.join(args.output, "tie_rate_summary.json")
        with open(summary_path, "w") as f:
            json.dump(all_results, f, indent=2)

        # Print reports
        for code_name in ALL_CODES:
            if code_name in all_results and "error" not in all_results[code_name]:
                print_code_report(all_results[code_name])
        print_summary_table(all_results)
        print(f"Summary saved to {summary_path}")
        return

    if args.code:
        result = analyze_tie_rate(args.code, n_runs=args.runs,
                                  topology_spec=args.topology)
        if "error" in result:
            print(f"ERROR: {result['error']}")
            return
        print_code_report(result)

        safe_name = args.code.replace("/", "_")
        fpath = os.path.join(args.output, f"tierate_{safe_name}.json")
        with open(fpath, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved to {fpath}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
