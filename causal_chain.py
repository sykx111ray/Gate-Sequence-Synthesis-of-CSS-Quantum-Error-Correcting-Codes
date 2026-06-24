"""
Causal Mechanism Verifier: col_deg → fill-in → 路由 → gate count.

通用跨码因果链追踪。支持所有 6 个 CSS 码（Steane, RS d=3/5, Reed-Muller,
Bicycle 72, Gross 144），自动检测拓扑，处理秩退化矩阵（BB/Gross）。

用法:
  python causal_chain.py --code 25_1_5_Rotated_Surface_Logical_0
  python causal_chain.py --all
  python causal_chain.py --code 72_12_6_BB_Code --topology bb-torus:6,6
"""

import argparse
import itertools
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

from quantum_mcts import get_grid_edges, split_css_stabilizers
from quantum_registry import QuantumCodeRegistry
from quantum_synthesizer import HeuristicRolloutSolver


# ============================================================================
# Topology helpers (mirrors pivot_solver.py logic)
# ============================================================================

def get_bb_torus_edges(l, m):
    """BB code toric topology: l*m sites, 2 qubits/site, degree 5."""
    num_sites = l * m
    edges = []
    for i in range(l):
        for j in range(m):
            a_idx = i * m + j
            b_idx = num_sites + i * m + j
            edges.append((a_idx, b_idx))           # intra-site
            i_next = (i + 1) % l
            edges.append((a_idx, i_next * m + j))   # +X A
            edges.append((b_idx, num_sites + i_next * m + j))  # +X B
            j_next = (j + 1) % m
            edges.append((a_idx, i * m + j_next))   # +Y A
            edges.append((b_idx, num_sites + i * m + j_next))  # +Y B
    return edges


def get_topology(code_name, num_qubits):
    """Auto-detect physical topology from code name."""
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

    # Steane, Reed-Muller, Hamming → all-to-all
    edges = list(itertools.combinations(range(num_qubits), 2))
    return edges, "all-to-all"


def parse_topology_spec(spec, num_qubits):
    """Parse explicit --topology flag, e.g. 'grid:5', 'bb-torus:6,6', 'all-to-all'."""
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
# CausalSolver — extends HeuristicRolloutSolver with per-step causal tracing
# ============================================================================

class CausalSolver(HeuristicRolloutSolver):
    """在每步消元后记录因果链中间变量，处理秩退化矩阵。"""

    def solve_with_causal_trace(self, matrix, strategy="random"):
        """
        Args:
            matrix: GF(2) matrix to eliminate.
            strategy: "random" | "mindeg"

        Returns:
            (gates, causal_trace) or (None, None) on failure.
        """
        m = matrix.copy()
        rows, cols = m.shape
        gates = []
        used = set()
        pivoted_rows = set()
        trace = []
        step = 0

        for row in range(rows):
            if not np.any(m[row]):
                continue
            available = [c for c in range(cols)
                         if m[row, c] == 1 and c not in used]

            if not available:
                # Rank-adaptive: skip dependent rows (e.g. Bicycle codes)
                nz_cols = set(np.where(m[row] == 1)[0])
                if nz_cols.issubset(used):
                    continue
                return None, None

            nz_before = int(np.sum(m))
            col_deg_before = {c: int(np.sum(m[:, c])) for c in available}

            if strategy == "mindeg":
                mw = min(col_deg_before.values())
                ties = [c for c, w in col_deg_before.items() if w == mw]
                pc = random.choice(ties)
            else:
                pc = random.choice(available)

            cw = col_deg_before[pc]
            used.add(pc)
            pivoted_rows.add(row)

            total_swap = 0
            total_path_len = 0
            target_count = 0

            for t in [c for c in range(cols) if c != pc and m[row, c] == 1]:
                m[:, t] ^= m[:, pc]
                route_gates = self._route_cnot(pc, t)
                gates.extend(route_gates)
                target_count += 1
                n_swap_gates = len(route_gates) - 1
                total_swap += n_swap_gates
                path = self._get_path(pc, t)
                total_path_len += len(path)

            nz_after = int(np.sum(m))
            fill_in = nz_after - nz_before

            avg_path = total_path_len / max(target_count, 1)
            avg_swap = total_swap / max(target_count, 1)

            trace.append({
                "step": step,
                "row": row,
                "pivot_col": pc,
                "col_deg": cw,
                "n_avail": len(available),
                "nz_before": nz_before,
                "nz_after": nz_after,
                "fill_in": fill_in,
                "n_targets": target_count,
                "total_swap": total_swap,
                "avg_path_len": round(avg_path, 2),
                "avg_swap_per_cnot": round(avg_swap, 2),
            })
            step += 1

        # Verify: only pivoted rows must have exactly one 1 (their pivot).
        # Dependent rows that were skipped may have residual entries — that's fine.
        for r in range(rows):
            if r not in pivoted_rows:
                continue
            if len(np.where(m[r] == 1)[0]) != 1:
                return None, None
        return gates, trace


# ============================================================================
# Analysis functions
# ============================================================================

def compute_step_correlations(steps):
    """Compute Pearson correlations between causal chain variables."""
    keys = ["col_deg", "fill_in", "n_targets",
            "avg_path_len", "avg_swap_per_cnot", "final_gates"]

    vals = {}
    for k in keys:
        vals[k] = np.array([s[k] for s in steps], dtype=float)

    corr = {}
    for k1 in keys:
        for k2 in keys:
            if k1 == k2:
                corr[f"{k1}_{k2}"] = 1.0
            else:
                v1, v2 = vals[k1], vals[k2]
                if np.std(v1) > 0 and np.std(v2) > 0:
                    corr[f"{k1}_{k2}"] = float(np.corrcoef(v1, v2)[0, 1])
                else:
                    corr[f"{k1}_{k2}"] = None
    return corr, {k: {"mean": float(np.mean(vals[k])),
                       "std": float(np.std(vals[k])),
                       "min": float(np.min(vals[k])),
                       "max": float(np.max(vals[k]))}
                  for k in keys}


def run_causal_analysis(code_name, n_runs=100, topology_spec=None):
    """Run causal chain analysis on one code for both random and mindeg."""
    config = QuantumCodeRegistry.get_code(code_name)
    x_stabs, _ = split_css_stabilizers(config["stabs"])

    # Count unique qubit indices across all stabilizers
    all_qubits = set()
    for s in x_stabs:
        for p in s.split("*"):
            all_qubits.add(int(p.strip()[1:]))
    n_qubits = max(all_qubits) + 1

    # Determine topology
    if topology_spec:
        topo, topo_name = parse_topology_spec(topology_spec, n_qubits)
    else:
        topo, topo_name = get_topology(code_name, n_qubits)

    solver = CausalSolver(topo, n_qubits)

    # Build initial matrix
    init = np.zeros((len(x_stabs), n_qubits), dtype=int)
    for i, s in enumerate(x_stabs):
        for p in s.split("*"):
            init[i, int(p.strip()[1:])] = 1

    results = {"random": None, "mindeg": None}

    for strategy in ["random", "mindeg"]:
        all_traces = []
        gate_counts = []
        for run_i in range(n_runs):
            random.seed(run_i)
            np.random.seed(run_i)
            g, tr = solver.solve_with_causal_trace(init.copy(), strategy)
            if g is not None and tr is not None:
                all_traces.append((len(g), tr))
                gate_counts.append(len(g))

        if not all_traces:
            print(f"  No successful runs for {strategy} on {code_name}!")
            continue

        # Flatten all steps
        steps = []
        for final_gates, tr in all_traces:
            for s in tr:
                s["final_gates"] = final_gates
                steps.append(s)

        corr, stats = compute_step_correlations(steps)

        results[strategy] = {
            "n_runs": len(all_traces),
            "n_steps": len(steps),
            "gate_count_mean": round(float(np.mean(gate_counts)), 1),
            "gate_count_std": round(float(np.std(gate_counts)), 1),
            "gate_count_min": int(np.min(gate_counts)),
            "gate_count_max": int(np.max(gate_counts)),
            "step_statistics": stats,
            "correlation_matrix": corr,
        }

    return {
        "code": code_name,
        "n_qubits": n_qubits,
        "n_x_stabs": len(x_stabs),
        "topology": topo_name,
        "n_runs_per_strategy": n_runs,
        "results": results,
    }


# ============================================================================
# Batch runner & reporting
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

# For codes needing explicit topology override
CODE_TOPOLOGY_OVERRIDES = {
    "72_12_6_BB_Code": "bb-torus:6,6",
    "90_10_10_BB_Code": "bb-torus:3,15",
    "108_12_6_BB_Code": "bb-torus:6,9",
    "144_12_12_Gross_Code": "bb-torus:6,12",
    "288_12_12_BB_Code": "bb-torus:12,12",
}


def run_all(n_runs=100, output_dir="evaluate_results"):
    """Run causal analysis on all 6 codes."""
    os.makedirs(output_dir, exist_ok=True)
    all_results = {}

    for i, code_name in enumerate(ALL_CODES):
        topo_override = CODE_TOPOLOGY_OVERRIDES.get(code_name)
        print(f"\n[{i+1}/{len(ALL_CODES)}] {code_name} "
              f"(topology: {topo_override or 'auto'}) ...")
        try:
            result = run_causal_analysis(code_name, n_runs=n_runs,
                                         topology_spec=topo_override)
            all_results[code_name] = result

            # Save individual result
            safe_name = code_name.replace("/", "_")
            fpath = os.path.join(output_dir, f"causal_{safe_name}.json")
            with open(fpath, "w") as f:
                json.dump(result, f, indent=2)
            print(f"  Saved to {fpath}")
        except Exception as e:
            print(f"  FAILED: {e}")
            all_results[code_name] = {"error": str(e)}

    # Save summary
    summary_path = os.path.join(output_dir, "causal_verification.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSummary saved to {summary_path}")

    # Print comparison table
    print_summary_table(all_results)
    return all_results


def print_summary_table(all_results):
    """Print cross-code causal chain comparison table."""
    link_pairs = [
        ("col_deg", "fill_in", "col_deg → fill_in"),
        ("fill_in", "avg_path_len", "fill_in → path_len"),
        ("avg_path_len", "avg_swap_per_cnot", "path_len → swap"),
        ("avg_swap_per_cnot", "final_gates", "swap → final_gates"),
        ("col_deg", "final_gates", "col_deg → final_gates"),
        ("fill_in", "final_gates", "fill_in → final_gates"),
        ("col_deg", "avg_swap_per_cnot", "col_deg → swap"),
    ]

    print("\n" + "=" * 100)
    print("CROSS-CODE CAUSAL CHAIN VERIFICATION")
    print("=" * 100)

    # Header
    print(f"\n{'Code':<20} {'Topo':<20} {'Strategy':<10} "
          f"{'Gates(mean)':>12} {'col→fill':>8} {'fill→path':>9} "
          f"{'path→swap':>9} {'swap→gate':>9} {'col→gate':>9}")
    print("-" * 100)

    for code_name in ALL_CODES:
        result = all_results.get(code_name, {})
        if "error" in result:
            print(f"  {code_name:<18} ERROR: {result['error']}")
            continue

        topo = result.get("topology", "?")
        for strategy in ["random", "mindeg"]:
            r = result.get("results", {}).get(strategy)
            if r is None:
                continue
            corr = r["correlation_matrix"]
            gates = r["gate_count_mean"]

            def c(k1, k2):
                v = corr.get(f"{k1}_{k2}")
                if v is None:
                    return "   N/A"
                return f"{v:+7.3f}"

            print(f"  {code_name:<18} {topo:<20} {strategy:<10} "
                  f"{gates:>12.1f} "
                  f"{c('col_deg','fill_in'):>8} "
                  f"{c('fill_in','avg_path_len'):>9} "
                  f"{c('avg_path_len','avg_swap_per_cnot'):>9} "
                  f"{c('avg_swap_per_cnot','final_gates'):>9} "
                  f"{c('col_deg','final_gates'):>9}")

    print("-" * 100)


def print_detailed_report(code_name, result):
    """Print detailed causal chain report for a single code."""
    print("\n" + "=" * 70)
    print(f"CAUSAL CHAIN: {code_name}")
    print(f"Topology: {result['topology']},  Qubits: {result['n_qubits']},  "
          f"X-stabs: {result['n_x_stabs']}")
    print("=" * 70)

    for strategy in ["random", "mindeg"]:
        r = result.get("results", {}).get(strategy)
        if r is None:
            continue

        print(f"\n--- Strategy: {strategy} ---")
        print(f"  Gate count: {r['gate_count_mean']:.1f} +/- {r['gate_count_std']:.1f}  "
              f"[{r['gate_count_min']}, {r['gate_count_max']}]")
        print(f"  Steps collected: {r['n_steps']} from {r['n_runs']} runs")

        stats = r["step_statistics"]
        print(f"\n  Step-level statistics:")
        for k in ["col_deg", "fill_in", "avg_path_len", "avg_swap_per_cnot"]:
            s = stats[k]
            print(f"    {k:<20}: mean={s['mean']:8.2f}  std={s['std']:8.2f}  "
                  f"min={s['min']:8.1f}  max={s['max']:8.1f}")

        corr = r["correlation_matrix"]
        print(f"\n  Key correlations:")
        pairs = [("col_deg", "fill_in"), ("fill_in", "avg_path_len"),
                  ("avg_path_len", "avg_swap_per_cnot"),
                  ("avg_swap_per_cnot", "final_gates"),
                  ("col_deg", "final_gates"), ("fill_in", "final_gates")]
        for k1, k2 in pairs:
            v = corr.get(f"{k1}_{k2}", "N/A")
            print(f"    {k1} → {k2:<20}: {v}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Causal chain verifier for CSS code gate synthesis")
    parser.add_argument("--code", type=str,
                        help="Single code name (e.g. 25_1_5_Rotated_Surface_Logical_0)")
    parser.add_argument("--all", action="store_true",
                        help="Run on all 6 codes")
    parser.add_argument("--runs", type=int, default=100,
                        help="Number of runs per strategy (default: 100)")
    parser.add_argument("--topology", type=str, default=None,
                        help="Override topology: grid:N, bb-torus:L,M, all-to-all")
    parser.add_argument("--output", type=str, default="evaluate_results",
                        help="Output directory (default: evaluate_results)")
    parser.add_argument("--list", action="store_true",
                        help="List all supported codes")
    args = parser.parse_args()

    if args.list:
        print("Supported codes for causal chain verification:")
        for i, c in enumerate(ALL_CODES):
            topo = CODE_TOPOLOGY_OVERRIDES.get(c, "auto-detect")
            print(f"  {i+1}. {c}  (topology: {topo})")
        return

    if args.all:
        run_all(n_runs=args.runs, output_dir=args.output)
        return

    if args.code:
        result = run_causal_analysis(args.code, n_runs=args.runs,
                                     topology_spec=args.topology)
        print_detailed_report(args.code, result)

        # Save result
        os.makedirs(args.output, exist_ok=True)
        safe_name = args.code.replace("/", "_")
        fpath = os.path.join(args.output, f"causal_{safe_name}.json")
        with open(fpath, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved to {fpath}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
