"""
BB 288 诊断：确认 MinDeg 是否真的劣于 Random。

对 288_12_12_BB_Code，分别运行 200 次 Random 和 200 次 MinDeg，
输出门数分解，并对比每步统计。
"""

import random
import time

import numpy as np

from oracle_search import (
    precompute_pair_costs, mindeg_ties, apply_pivot,
    get_bb_torus_edges,
)
from quantum_registry import QuantumCodeRegistry
from quantum_mcts import split_css_stabilizers


def run_strategy(init, pair_costs, strategy, n_runs=200):
    """Run 'random' or 'mindeg' pivot strategy for N runs."""
    rows, cols = init.shape
    gate_counts = []
    cnot_counts = []
    swap_counts = []

    # Per-step tracking (for diagnostic)
    step_gate_sums = None
    step_counts = None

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

            if strategy == "mindeg":
                ties = mindeg_ties(m, row, used)
                if ties is None:
                    ok = False; break
                if not ties:
                    continue
                pc, _ = random.choice(ties)
            else:  # random
                avail = [c for c in range(cols) if m[row, c] == 1 and c not in used]
                if not avail:
                    nz_cols = set(np.where(m[row] == 1)[0])
                    if nz_cols.issubset(used):
                        continue
                    ok = False; break
                pc = random.choice(avail)

            used.add(pc)
            pivoted.add(row)
            result = apply_pivot(m, row, pc, pair_costs)
            if result is None:
                ok = False; break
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
                ok = False; break

        if ok:
            gate_counts.append(total_gates)
            cnot_counts.append(total_cnot)
            swap_counts.append(total_swap)

    return {
        "total_mean": round(float(np.mean(gate_counts)), 1),
        "total_std": round(float(np.std(gate_counts)), 1),
        "total_min": int(np.min(gate_counts)),
        "total_max": int(np.max(gate_counts)),
        "cnot_mean": round(float(np.mean(cnot_counts)), 1),
        "cnot_std": round(float(np.std(cnot_counts)), 1),
        "swap_mean": round(float(np.mean(swap_counts)), 1),
        "swap_std": round(float(np.std(swap_counts)), 1),
        "n_valid": len(gate_counts),
    }


def main():
    code_name = "288_12_12_BB_Code"

    print("Loading BB 288 code ...", flush=True)
    config = QuantumCodeRegistry.get_code(code_name)
    x_stabs, _ = split_css_stabilizers(config["stabs"])
    n_qubits = 288
    topo = get_bb_torus_edges(12, 12)
    topo_name = "bb-torus(12x12)"

    init = np.zeros((len(x_stabs), n_qubits), dtype=int)
    for i, s in enumerate(x_stabs):
        for p in s.split("*"):
            init[i, int(p.strip()[1:])] = 1

    print(f"  Qubits: {n_qubits}, X-stabs: {len(x_stabs)}, Topo: {topo_name}")
    print(f"  Precomputing pair costs ({n_qubits}x{n_qubits}) ...", flush=True)
    t0 = time.time()
    pair_costs, _ = precompute_pair_costs(topo, n_qubits)
    print(f"  Done ({time.time()-t0:.1f}s)", flush=True)

    # Run Random (200 runs)
    print(f"\n[1/2] Random pivot strategy (200 runs) ...", flush=True)
    t0 = time.time()
    rand = run_strategy(init, pair_costs, "random", n_runs=200)
    print(f"  Done ({time.time()-t0:.1f}s): {rand['n_valid']}/200 valid", flush=True)

    # Run MinDeg (200 runs)
    print(f"[2/2] MinDeg pivot strategy (200 runs) ...", flush=True)
    t0 = time.time()
    mindeg = run_strategy(init, pair_costs, "mindeg", n_runs=200)
    print(f"  Done ({time.time()-t0:.1f}s): {mindeg['n_valid']}/200 valid", flush=True)

    # Compare
    print(f"\n{'='*70}")
    print(f"BB 288 DIAGNOSIS: Random vs MinDeg")
    print(f"{'='*70}")
    print(f"\n{'Strategy':<10} {'Total':>12} {'CNOT':>12} {'SWAP':>12} {'SWAP%':>7}")
    print(f"{'-'*58}")
    print(f"  {'Random':<8} {rand['total_mean']:>12.1f} {rand['cnot_mean']:>12.1f} "
          f"{rand['swap_mean']:>12.1f} {rand['swap_mean']/max(rand['total_mean'],1)*100:>6.1f}%")
    print(f"  {'MinDeg':<8} {mindeg['total_mean']:>12.1f} {mindeg['cnot_mean']:>12.1f} "
          f"{mindeg['swap_mean']:>12.1f} {mindeg['swap_mean']/max(mindeg['total_mean'],1)*100:>6.1f}%")

    diff_total = mindeg['total_mean'] - rand['total_mean']
    diff_cnot = mindeg['cnot_mean'] - rand['cnot_mean']
    diff_swap = mindeg['swap_mean'] - rand['swap_mean']

    print(f"\n  MinDeg − Random: total={diff_total:+.1f}, cnot={diff_cnot:+.1f}, swap={diff_swap:+.1f}")

    if diff_total > 0:
        print(f"\n  >>> WARNING: MinDeg is WORSE than Random by {diff_total:.0f} gates on average <<<")
        print(f"  >>> CNOT change: {diff_cnot:+.0f}, SWAP change: {diff_swap:+.0f} <<<")
        print(f"  >>> MinDeg increases {100*diff_swap/max(diff_total,1):.0f}% from SWAP <<<")
    else:
        print(f"\n  >>> MinDeg is better by {-diff_total:.0f} gates <<<")

    print(f"\n  Std ranges:")
    print(f"    Random:  total=[{rand['total_mean']-2*rand['total_std']:.0f}, {rand['total_mean']+2*rand['total_std']:.0f}]")
    print(f"    MinDeg:  total=[{mindeg['total_mean']-2*mindeg['total_std']:.0f}, {mindeg['total_mean']+2*mindeg['total_std']:.0f}]")


if __name__ == "__main__":
    main()
