"""
实验四：Torus 瓶颈分析

分解 Bicycle 72 / Gross 144 的改善空间：
  Pivot 选择改善 / Tie-breaking 空间 / Routing 固有开销

判定 pivot 是否饱和，routing 是否成为主瓶颈。

依赖 oracle_search.py 的 pair_costs 和 apply_pivot 函数。

用法:
  python bottleneck_analysis.py --all
  python bottleneck_analysis.py --code 72_12_6_BB_Code --topology bb-torus:6,6
"""

import argparse
import itertools
import json
import os
import random
import time

import numpy as np

from oracle_search import (
    precompute_pair_costs, mindeg_ties, apply_pivot,
    get_topology, parse_topology_spec, oracle_sample, run_mindeg_random,
)
from quantum_registry import QuantumCodeRegistry
from quantum_mcts import split_css_stabilizers


# ============================================================================
# Random Pivot Strategy (baseline — no MinDeg)
# ============================================================================

def run_random_strategy(init, pair_costs, n_runs=100):
    """Random pivot selection (NOT MinDeg) — baseline for pivot improvement."""
    rows, cols = init.shape
    gate_counts = []
    cnot_counts = []
    swap_counts = []

    for seed in range(n_runs):
        random.seed(seed)
        np.random.seed(seed)
        m = init.copy()
        used = set()
        total_gates = 0
        total_cnot = 0
        total_swap = 0
        pivoted = set()
        ok = True

        for row in range(rows):
            if not np.any(m[row]):
                continue
            avail = [c for c in range(cols) if m[row, c] == 1 and c not in used]
            if not avail:
                nz_cols = set(np.where(m[row] == 1)[0])
                if nz_cols.issubset(used):
                    continue
                ok = False
                break

            pc = random.choice(avail)  # Random pivot (not MinDeg!)
            used.add(pc)
            pivoted.add(row)
            result = apply_pivot(m, row, pc, pair_costs)
            if result is None:
                ok = False
                break
            c_added, s_added, t_added = result
            total_gates += t_added
            total_cnot += c_added
            total_swap += s_added

        if not ok:
            continue
        for r in range(rows):
            if r not in pivoted:
                continue
            if len(np.where(m[r] == 1)[0]) != 1:
                ok = False
                break
        if ok:
            gate_counts.append(total_gates)
            cnot_counts.append(total_cnot)
            swap_counts.append(total_swap)

    if not gate_counts:
        return None

    return {
        "total_mean": round(float(np.mean(gate_counts)), 1),
        "total_std": round(float(np.std(gate_counts)), 1),
        "total_min": int(np.min(gate_counts)),
        "total_max": int(np.max(gate_counts)),
        "cnot_mean": round(float(np.mean(cnot_counts)), 1),
        "cnot_std": round(float(np.std(cnot_counts)), 1),
        "swap_mean": round(float(np.mean(swap_counts)), 1),
        "swap_std": round(float(np.std(swap_counts)), 1),
    }


# ============================================================================
# Bottleneck Analysis
# ============================================================================

def analyze_bottleneck(code_name, topology_spec=None, n_sample=5000, n_runs=100):
    """Decompose improvement space into pivot / tiebreak / routing.

    Returns dict with all metrics.
    """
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

    pair_costs, _ = precompute_pair_costs(topo, n_qubits)

    # 1. Random pivot baseline
    print(f"\n[1/3] Random pivot baseline ({n_runs} runs) ...", flush=True)
    t0 = time.time()
    random_data = run_random_strategy(init, pair_costs, n_runs=n_runs)
    print(f"  done ({time.time()-t0:.1f}s)")

    # 2. MinDeg + Random
    print(f"[2/3] MinDeg+Random ({n_runs} runs) ...", flush=True)
    t0 = time.time()
    mindeg_data = run_mindeg_random(init, pair_costs, n_runs=n_runs)
    print(f"  done ({time.time()-t0:.1f}s)")

    # 3. Oracle (sampled)
    print(f"[3/3] Oracle sampling ({n_sample} samples) ...", flush=True)
    t0 = time.time()
    oracle_data, err = oracle_sample(init, pair_costs, n_samples=n_sample)
    if oracle_data is None:
        print(f"  FAILED: {err}")
        return {"error": err}
    print(f"  done ({time.time()-t0:.1f}s)")

    if random_data is None or mindeg_data is None:
        return {"error": "Random or MinDeg data collection failed"}

    # ---- Decompose improvement space ----

    # Lower bound: if routing cost was 0 (all-to-all), total = logical CNOT count
    # We use the Oracle's CNOT count as the best achievable logical CNOT count
    lower_bound = oracle_data["best_cnot"]

    random_total = random_data["total_mean"]
    mindeg_total = mindeg_data["total_mean"]
    oracle_total = oracle_data["best"]

    total_space = random_total - lower_bound
    pivot_gain = random_total - mindeg_total
    tiebreak_gain = mindeg_total - oracle_total
    routing_remain = oracle_total - lower_bound

    result = {
        "code": code_name,
        "topology": topo_name,
        "n_qubits": n_qubits,
        "n_x_stabs": len(x_stabs),

        # Per-strategy metrics
        "random": random_data,
        "mindeg": mindeg_data,
        "oracle": {
            "total": oracle_total,
            "cnot": oracle_data["best_cnot"],
            "swap": oracle_data["best_swap"],
        },

        # Lower bound
        "lower_bound_cnot": lower_bound,

        # Bottleneck decomposition
        "total_improvement_space": round(total_space, 1),
        "pivot_gain": round(pivot_gain, 1),
        "tiebreak_gain": round(tiebreak_gain, 1),
        "routing_remaining": round(routing_remain, 1),
        "pivot_gain_pct": round(pivot_gain / max(total_space, 1) * 100, 1),
        "tiebreak_gain_pct": round(tiebreak_gain / max(total_space, 1) * 100, 1),
        "routing_remaining_pct": round(routing_remain / max(total_space, 1) * 100, 1),

        # SWAP ratios
        "random_swap_pct": round(random_data["swap_mean"] / max(random_total, 1) * 100, 1),
        "mindeg_swap_pct": round(mindeg_data["swap_mean"] / max(mindeg_total, 1) * 100, 1),
        "oracle_swap_pct": round(oracle_data["best_swap"] / max(oracle_total, 1) * 100, 1),
    }

    # Where does MinDeg improvement come from?
    random_cnot = random_data["cnot_mean"]
    random_swap = random_data["swap_mean"]
    mindeg_cnot = mindeg_data["cnot_mean"]
    mindeg_swap = mindeg_data["swap_mean"]

    cnot_reduction = random_cnot - mindeg_cnot
    swap_reduction = random_swap - mindeg_swap
    total_reduction = pivot_gain

    result["mindeg_cnot_reduction"] = round(cnot_reduction, 1)
    result["mindeg_swap_reduction"] = round(swap_reduction, 1)
    result["mindeg_cnot_reduction_pct"] = round(
        cnot_reduction / max(total_reduction, 1) * 100, 1)
    result["mindeg_swap_reduction_pct"] = round(
        swap_reduction / max(total_reduction, 1) * 100, 1)

    return result


# ============================================================================
# Output
# ============================================================================

def print_bottleneck_report(result):
    """Pretty-print bottleneck analysis for one code."""
    r = result
    print(f"\n{'='*70}")
    print(f"BOTTLENECK ANALYSIS: {r['code']}")
    print(f"  Topology: {r['topology']}, Qubits: {r['n_qubits']}, "
          f"X-stabs: {r['n_x_stabs']}")
    print(f"{'='*70}")

    # Gate count decomposition
    rand = r["random"]
    md = r["mindeg"]
    orc = r["oracle"]

    print(f"\n{'Strategy':<15} {'Total':>8} {'CNOT':>8} {'SWAP':>8} {'SWAP%':>7}")
    print(f"{'-'*50}")
    print(f"  {'Random':<13} {rand['total_mean']:>8.1f} {rand['cnot_mean']:>8.1f} "
          f"{rand['swap_mean']:>8.1f} {r['random_swap_pct']:>6.1f}%")
    print(f"  {'MinDeg':<13} {md['total_mean']:>8.1f} {md['cnot_mean']:>8.1f} "
          f"{md['swap_mean']:>8.1f} {r['mindeg_swap_pct']:>6.1f}%")
    print(f"  {'Oracle(s)':<13} {orc['total']:>8} {orc['cnot']:>8} "
          f"{orc['swap']:>8} {r['oracle_swap_pct']:>6.1f}%")
    print(f"  {'LowerBound':<13} {r['lower_bound_cnot']:>8}  "
          f"{'(routing=0 CNOT only)':>20}")

    # Improvement decomposition
    print(f"\nImprovement Decomposition:")
    print(f"  {'-'*55}")
    print(f"  Total space (Random - LowerBound):  "
          f"{r['total_improvement_space']:>8.1f} (100.0%)")
    print(f"  -- Pivot selection (MinDeg):         "
          f"{r['pivot_gain']:>8.1f} ({r['pivot_gain_pct']:>5.1f}%)")
    print(f"  -- Tie-breaking (Oracle):            "
          f"{r['tiebreak_gain']:>8.1f} ({r['tiebreak_gain_pct']:>5.1f}%)")
    print(f"  -- Routing irreducible:              "
          f"{r['routing_remaining']:>8.1f} ({r['routing_remaining_pct']:>5.1f}%)")

    # Where does MinDeg improvement come from?
    print(f"\nMinDeg improvement breakdown:")
    print(f"  Total reduction:   {r['pivot_gain']:.1f} gates")
    print(f"  -- CNOT reduction: {r['mindeg_cnot_reduction']:.1f} "
          f"({r['mindeg_cnot_reduction_pct']:.1f}%)")
    print(f"  -- SWAP reduction: {r['mindeg_swap_reduction']:.1f} "
          f"({r['mindeg_swap_reduction_pct']:.1f}%)")

    # Verdict
    rp = r["routing_remaining_pct"]
    pp = r["pivot_gain_pct"]
    tp = r["tiebreak_gain_pct"]

    print(f"\n>>> Verdict: ", end="")
    if rp > 70:
        print(f"ROUTING is the dominant bottleneck ({rp:.0f}% of remaining cost). "
              f"Pivot optimization is near-saturated.")
    elif pp > 50:
        print(f"PIVOT selection still has significant room ({pp:.0f}%). "
              f"MinDeg is helpful but not optimal yet.")
    elif tp > 20:
        print(f"TIE-BREAKING has substantial space ({tp:.0f}%). "
              f"V-Net or better heuristics could help significantly.")
    else:
        print(f"Balanced bottleneck. Pivot={pp:.0f}%, "
              f"TieBreak={tp:.0f}%, Routing={rp:.0f}%.")
    print()


def print_bottleneck_summary(all_results):
    """Cross-code bottleneck summary table."""
    print(f"\n{'='*95}")
    print(f"CROSS-CODE BOTTLENECK SUMMARY")
    print(f"{'='*95}")
    print(f"\n{'Code':<35} {'Pivot%':>7} {'TieBr%':>7} {'Route%':>7} "
          f"{'SWAP%':>7} {'Verdict'}")
    print("-" * 95)

    order = [
        "7_1_3_Steane_Code",
        "9_1_3_Rotated_Surface_Logical_0",
        "15_1_3_Reed_Muller_Code",
        "25_1_5_Rotated_Surface_Logical_0",
        "72_12_6_BB_Code",
        "144_12_12_Gross_Code",
    ]

    for code_name in order:
        r = all_results.get(code_name, {})
        if "error" in r:
            print(f"  {code_name:<33} ERROR: {r['error']}")
            continue

        pp = r["pivot_gain_pct"]
        tp = r["tiebreak_gain_pct"]
        rp = r["routing_remaining_pct"]
        sp = r.get("oracle_swap_pct", r.get("mindeg_swap_pct", 0))

        if rp > 70:
            verdict = "ROUTING dominates"
        elif pp > 50:
            verdict = "PIVOT has room"
        elif tp > 20:
            verdict = "Tie-break feasible"
        else:
            verdict = "Balanced"

        print(f"  {code_name:<33} {pp:>6.1f}% {tp:>6.1f}% {rp:>6.1f}% "
              f"{sp:>6.1f}% {verdict}")

    print("-" * 95)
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
        description="Bottleneck analysis: pivot vs tie-break vs routing")
    parser.add_argument("--code", type=str, help="Single code name")
    parser.add_argument("--all", action="store_true",
                        help="Run on all codes")
    parser.add_argument("--topology", type=str, default=None,
                        help="Topology override")
    parser.add_argument("--sample", type=int, default=5000,
                        help="Oracle sample count (default: 5000)")
    parser.add_argument("--runs", type=int, default=50,
                        help="Random/MinDeg runs (default: 50)")
    parser.add_argument("--output", type=str, default="evaluate_results",
                        help="Output directory")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for i, c in enumerate(ALL_CODES):
            topo = CODE_TOPOLOGY_OVERRIDES.get(c, "auto-detect")
            print(f"  {i+1}. {c}  (topology: {topo})")
        return

    os.makedirs(args.output, exist_ok=True)

    if args.all:
        all_results = {}
        for i, code_name in enumerate(ALL_CODES):
            topo_override = CODE_TOPOLOGY_OVERRIDES.get(code_name)
            print(f"\n[{i+1}/{len(ALL_CODES)}] {code_name}")
            result = analyze_bottleneck(
                code_name, topology_spec=topo_override,
                n_sample=args.sample, n_runs=args.runs)
            all_results[code_name] = result

            if "error" not in result:
                print_bottleneck_report(result)

            safe_name = code_name.replace("/", "_")
            fpath = os.path.join(args.output, f"bottleneck_{safe_name}.json")
            with open(fpath, "w") as f:
                json.dump(result, f, indent=2, default=str)

        summary_path = os.path.join(args.output, "bottleneck_summary.json")
        with open(summary_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)

        print_bottleneck_summary(all_results)
        print(f"Summary saved to {summary_path}")
        return

    if args.code:
        result = analyze_bottleneck(
            args.code, topology_spec=args.topology,
            n_sample=args.sample, n_runs=args.runs)
        if "error" not in result:
            print_bottleneck_report(result)

        safe_name = args.code.replace("/", "_")
        fpath = os.path.join(args.output, f"bottleneck_{safe_name}.json")
        with open(fpath, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"Saved to {fpath}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
