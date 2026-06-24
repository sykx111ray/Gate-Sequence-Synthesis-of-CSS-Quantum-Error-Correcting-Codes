"""
实验二：Oracle Search — MinDeg tie-breaking 理论最优解搜索

对 4 个小码（Steane, RS d=3, RS d=5, Reed-Muller）：DFS 暴力搜索所有
MinDeg tie-breaking 路径，找到理论最优门数（Oracle）。

对大码（Bicycle 72, Gross 144）：随机采样 10000 条路径，报告找到的最好结果。

对比 Oracle vs MinDeg+Random vs V-Net，判断 3-6% 改善是结构天花板还是模型不足。

用法:
  python oracle_search.py --all
  python oracle_search.py --code 25_1_5_Rotated_Surface_Logical_0
  python oracle_search.py --code 72_12_6_BB_Code --topology bb-torus:6,6 --sample 10000
"""

import argparse
import itertools
import json
import os
import random
import sys
import time
from collections import defaultdict

import networkx as nx
import numpy as np

from quantum_mcts import get_grid_edges, split_css_stabilizers
from quantum_registry import QuantumCodeRegistry


# ============================================================================
# Topology helpers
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
# Precompute routing costs
# ============================================================================

def precompute_pair_costs(topo_edges, num_qubits):
    """Precompute gate cost for routing a CNOT between every qubit pair.

    Returns:
        costs: dict of (u,v) -> (total, cnot, swap)
            - cnot: always 1 (the actual logical CNOT at path[1])
            - swap: the SWAP CNOT overhead (0 for adjacent, 6*(L-2) otherwise)
            - total: cnot + swap (= 1 for adjacent, 6*(L-2)+1 otherwise)
        paths: dict of (u,v) -> shortest_path
    """
    G = nx.Graph()
    G.add_nodes_from(range(num_qubits))
    G.add_edges_from(topo_edges)

    costs = {}
    paths = {}
    for u in range(num_qubits):
        for v in range(num_qubits):
            if u == v:
                costs[(u, v)] = (0, 0, 0)
                paths[(u, v)] = []
            elif G.has_edge(u, v):
                costs[(u, v)] = (1, 1, 0)
                paths[(u, v)] = [u, v]
            else:
                try:
                    path = nx.shortest_path(G, u, v)
                    L = len(path)
                    swap_cnt = 6 * (L - 2)
                    cnot_cnt = 1
                    costs[(u, v)] = (swap_cnt + cnot_cnt, cnot_cnt, swap_cnt)
                    paths[(u, v)] = path
                except nx.NetworkXNoPath:
                    costs[(u, v)] = (float("inf"), float("inf"), float("inf"))
                    paths[(u, v)] = None
    return costs, paths


# ============================================================================
# MinDeg Solver Core (extracted, no HeuristicRolloutSolver dependency)
# ============================================================================

class MinDegState:
    """Immutable snapshot of the elimination state."""
    __slots__ = ("matrix", "row", "used", "gate_count")

    def __init__(self, matrix, row, used, gate_count):
        self.matrix = matrix
        self.row = row
        self.used = used      # frozenset of pivot column indices
        self.gate_count = gate_count

    def key(self):
        """Hashable dedup key: (row, used, matrix hash)."""
        m_bytes = self.matrix.tobytes()
        return (self.row, self.used, hash(m_bytes))


def mindeg_ties(matrix, row, used):
    """Return sorted list of MinDeg tie columns at the given row.

    Returns:
        ties: list of (col_index, col_degree) — sorted by col_index.
        Returns empty list if no pivots available (dependent row).
        Returns None if elimination fails.
    """
    rows, cols = matrix.shape
    avail = [c for c in range(cols) if matrix[row, c] == 1 and c not in used]

    if not avail:
        nz_cols = set(np.where(matrix[row] == 1)[0])
        if nz_cols.issubset(used):
            return []  # dependent row — skip
        return None   # real failure

    col_weights = {c: int(np.sum(matrix[:, c])) for c in avail}
    min_w = min(col_weights.values())
    return sorted([(c, min_w) for c, w in col_weights.items() if w == min_w],
                  key=lambda x: x[0])


def apply_pivot(matrix, row, pivot_col, pair_costs):
    """Apply pivot at (row, pivot_col). Returns (cnot_added, swap_added, total_added).

    Caller should pass a copy of the matrix (modified in-place).
    """
    rows, cols = matrix.shape
    cnot_added = 0
    swap_added = 0
    for t in range(cols):
        if t != pivot_col and matrix[row, t] == 1:
            matrix[:, t] ^= matrix[:, pivot_col]
            total_cost, cnot_cost, swap_cost = pair_costs.get(
                (pivot_col, t), (float("inf"), float("inf"), float("inf")))
            if total_cost == float("inf"):
                return None
            cnot_added += cnot_cost
            swap_added += swap_cost
    return (cnot_added, swap_added, cnot_added + swap_added)


def quick_estimate(matrix, pair_costs, n_runs=10):
    """Run a few MinDeg+random paths to get an initial upper bound.

    Returns (best_total, best_cnot, best_swap) or None."""
    best_total = float("inf")
    best_cnot = 0
    best_swap = 0
    rows, cols = matrix.shape

    for seed in range(n_runs):
        random.seed(seed)
        np.random.seed(seed)
        m = matrix.copy()
        used = set()
        total_gates = 0
        total_cnot = 0
        total_swap = 0
        pivoted = set()
        ok = True

        for row in range(rows):
            if not np.any(m[row]):
                continue
            ties = mindeg_ties(m, row, used)
            if ties is None:
                ok = False
                break
            if not ties:
                continue  # dependent row

            pc, _ = random.choice(ties)
            used.add(pc)
            pivoted.add(row)
            result = apply_pivot(m, row, pc, pair_costs)
            if result is None:
                ok = False
                break
            cnot_added, swap_added, total_added = result
            total_cnot += cnot_added
            total_swap += swap_added
            total_gates += total_added

        if not ok:
            continue
        for r in range(rows):
            if r not in pivoted:
                continue
            if len(np.where(m[r] == 1)[0]) != 1:
                ok = False
                break
        if ok and total_gates < best_total:
            best_total = total_gates
            best_cnot = total_cnot
            best_swap = total_swap

    if best_total == float("inf"):
        return None
    return (int(best_total), int(best_cnot), int(best_swap))


# ============================================================================
# DFS Oracle (exact, for small codes)
# ============================================================================

def oracle_dfs(matrix, pair_costs, timeout_sec=300):
    """DFS over MinDeg tie-breaking tree. Returns (best_total, best_cnot, best_swap)."""
    m = matrix.copy()
    rows, cols = m.shape

    init = quick_estimate(m, pair_costs, n_runs=20)
    if init is None:
        return None, "No valid initial bound"

    best_total, best_cnot, best_swap = init
    visited = set()
    nodes_explored = 0
    t0 = time.time()

    def dfs(m_state, row, used_frozen, gate_count, cnot_count, swap_count):
        nonlocal best_total, best_cnot, best_swap, nodes_explored

        if time.time() - t0 > timeout_sec:
            return

        nodes_explored += 1
        if nodes_explored % 100000 == 0:
            elapsed = time.time() - t0
            print(f"    [{elapsed:.0f}s] nodes={nodes_explored}, best={best_total}", flush=True)

        if row >= rows:
            pivoted = set(used_frozen)
            for r in range(rows):
                if r not in pivoted:
                    continue
                nz = len(np.where(m_state[r] == 1)[0])
                if nz != 1:
                    return
            if gate_count < best_total:
                best_total = gate_count
                best_cnot = cnot_count
                best_swap = swap_count
            return

        if not np.any(m_state[row]):
            dfs(m_state, row + 1, used_frozen, gate_count, cnot_count, swap_count)
            return

        ties = mindeg_ties(m_state, row, used_frozen)
        if ties is None:
            return
        if not ties:
            dfs(m_state, row + 1, used_frozen, gate_count, cnot_count, swap_count)
            return

        state_key = (row, used_frozen, hash(m_state.tobytes()))
        if state_key in visited:
            return
        visited.add(state_key)

        # Branch on each tie candidate
        for pc, _ in ties:
            m2 = m_state.copy()
            result = apply_pivot(m2, row, pc, pair_costs)
            if result is None:
                continue

            c_added, s_added, t_added = result
            new_total = gate_count + t_added
            if new_total >= best_total:
                continue  # prune

            dfs(m2, row + 1, frozenset(used_frozen | {pc}),
                new_total, cnot_count + c_added, swap_count + s_added)

    dfs(m, 0, frozenset(), 0, 0, 0)
    elapsed = time.time() - t0
    return (best_total, best_cnot, best_swap), \
        f"nodes={nodes_explored}, time={elapsed:.1f}s"


# ============================================================================
# Sampling Oracle (for large codes where DFS is infeasible)
# ============================================================================

def oracle_sample(matrix, pair_costs, n_samples=10000):
    """Randomly sample N tie-breaking paths and report best found."""
    rows, cols = matrix.shape
    best_total = float("inf")
    best_cnot = 0
    best_swap = 0
    gate_counts = []
    failures = 0

    for seed in range(n_samples):
        random.seed(seed)
        np.random.seed(seed)
        m = matrix.copy()
        used = set()
        total_gates = 0
        total_cnot = 0
        total_swap = 0
        pivoted = set()
        ok = True

        for row in range(rows):
            if not np.any(m[row]):
                continue
            ties = mindeg_ties(m, row, used)
            if ties is None:
                ok = False
                break
            if not ties:
                continue

            pc, _ = random.choice(ties)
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
            failures += 1
            continue

        for r in range(rows):
            if r not in pivoted:
                continue
            if len(np.where(m[r] == 1)[0]) != 1:
                ok = False
                break

        if ok:
            gate_counts.append(total_gates)
            if total_gates < best_total:
                best_total = total_gates
                best_cnot = total_cnot
                best_swap = total_swap

    if not gate_counts:
        return None, f"all {n_samples} failed"

    return {
        "best": best_total,
        "best_cnot": best_cnot,
        "best_swap": best_swap,
        "mean": round(float(np.mean(gate_counts)), 1),
        "std": round(float(np.std(gate_counts)), 1),
        "min": int(np.min(gate_counts)),
        "max": int(np.max(gate_counts)),
        "n_valid": len(gate_counts),
        "n_failures": failures,
        "p5": int(np.percentile(gate_counts, 5)),
        "p25": int(np.percentile(gate_counts, 25)),
        "p50": int(np.percentile(gate_counts, 50)),
    }, None


# ============================================================================
# Full analysis for one code
# ============================================================================

def run_oracle(code_name, topology_spec=None, n_sample=10000, timeout=600):
    """Run oracle search for one code. Chooses DFS vs sampling automatically."""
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

    pair_costs, _paths = precompute_pair_costs(topo, n_qubits)

    result = {
        "code": code_name,
        "topology": topo_name,
        "n_qubits": n_qubits,
        "n_x_stabs": len(x_stabs),
        "method": None,
    }

    # Estimate tie tree size to choose method
    m_test = init.copy()
    path_product = 1
    used_test = set()
    for row in range(len(x_stabs)):
        if not np.any(m_test[row]):
            continue
        ties = mindeg_ties(m_test, row, used_test)
        if ties is None:
            break
        if not ties:
            continue
        path_product *= len(ties)
        if path_product > 50000:
            break
        pc, _ = ties[0]  # deterministic pick for estimate
        used_test.add(pc)
        _ = apply_pivot(m_test, row, pc, pair_costs)

    print(f"\n{'='*60}")
    print(f"ORACLE SEARCH: {code_name}")
    print(f"  Topology: {topo_name}, Qubits: {n_qubits}, X-stabs: {len(x_stabs)}")
    print(f"  Estimated path count: {path_product:.0f}")

    if path_product <= 50000:
        print(f"  Method: DFS (exact)")
        result["method"] = "dfs"
        oracle_value, info = oracle_dfs(init, pair_costs, timeout_sec=timeout)
        if oracle_value is None:
            result["error"] = info
        else:
            best_total, best_cnot, best_swap = oracle_value
            result["oracle_total"] = best_total
            result["oracle_cnot"] = best_cnot
            result["oracle_swap"] = best_swap
            result["dfs_info"] = info
    else:
        print(f"  Method: sampling (n={n_sample})")
        result["method"] = "sampling"
        oracle_data, err = oracle_sample(init, pair_costs, n_samples=n_sample)
        if oracle_data is None:
            result["error"] = err
        else:
            result["oracle_total"] = oracle_data["best"]
            result["oracle_cnot"] = oracle_data["best_cnot"]
            result["oracle_swap"] = oracle_data["best_swap"]
            result["sample_stats"] = {
                k: v for k, v in oracle_data.items()
                if k not in ("best", "best_cnot", "best_swap")
            }

    if "oracle_total" in result:
        print(f"  Oracle best: {result['oracle_total']} gates (CNOT={result['oracle_cnot']}, SWAP={result['oracle_swap']})")
        if "dfs_info" in result:
            print(f"  DFS stats: {result['dfs_info']}")
        elif "sample_stats" in result:
            s = result["sample_stats"]
            print(f"  Sampling: best={s['min']}, mean={s['mean']}, "
                  f"std={s['std']}, median={s['p50']}")

    return result, init, pair_costs


# ============================================================================
# MinDeg + Random baseline (for comparison)
# ============================================================================

def run_mindeg_random(init, pair_costs, n_runs=100):
    """MinDeg with random tie-breaking, averaged over N runs."""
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
            ties = mindeg_ties(m, row, used)
            if ties is None:
                ok = False
                break
            if not ties:
                continue
            pc, _ = random.choice(ties)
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
# Main entry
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

# V-Net results from previous experiments (for comparison)
VNET_GATES = {
    "25_1_5_Rotated_Surface_Logical_0": 96,
    "72_12_6_BB_Code": 6978,
}


def main():
    parser = argparse.ArgumentParser(
        description="Oracle search: MinDeg tie-breaking theoretical optimum")
    parser.add_argument("--code", type=str, help="Single code name")
    parser.add_argument("--all", action="store_true",
                        help="Run on all codes")
    parser.add_argument("--topology", type=str, default=None,
                        help="Topology override")
    parser.add_argument("--sample", type=int, default=10000,
                        help="Number of random samples for large codes (default: 10000)")
    parser.add_argument("--timeout", type=int, default=600,
                        help="DFS timeout in seconds (default: 600)")
    parser.add_argument("--output", type=str, default="evaluate_results",
                        help="Output directory")
    parser.add_argument("--list", action="store_true",
                        help="List supported codes")
    args = parser.parse_args()

    if args.list:
        print("Supported codes for oracle search:")
        for i, c in enumerate(ALL_CODES):
            topo = CODE_TOPOLOGY_OVERRIDES.get(c, "auto-detect")
            print(f"  {i+1}. {c}  (topology: {topo})")
        return

    os.makedirs(args.output, exist_ok=True)

    if args.all:
        all_results = {}
        for i, code_name in enumerate(ALL_CODES):
            topo_override = CODE_TOPOLOGY_OVERRIDES.get(code_name)
            result, init, pair_costs = run_oracle(
                code_name, topology_spec=topo_override,
                n_sample=args.sample, timeout=args.timeout)

            # Add MinDeg+Random baseline
            if "error" not in result:
                md = run_mindeg_random(init, pair_costs, n_runs=100)
                if md:
                    result["mindeg_random"] = md
                # Add V-Net if available
                if code_name in VNET_GATES:
                    result["vnet_gates"] = VNET_GATES[code_name]

            all_results[code_name] = result

            # Save individual
            safe_name = code_name.replace("/", "_")
            fpath = os.path.join(args.output, f"oracle_{safe_name}.json")
            with open(fpath, "w") as f:
                json.dump(result, f, indent=2, default=str)

        # Save summary
        summary_path = os.path.join(args.output, "oracle_summary.json")
        with open(summary_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)

        # Print comparison table
        print_oracle_table(all_results)
        print(f"\nSummary saved to {summary_path}")
        return

    if args.code:
        result, init, pair_costs = run_oracle(
            args.code, topology_spec=args.topology,
            n_sample=args.sample, timeout=args.timeout)
        if "error" not in result:
            md = run_mindeg_random(init, pair_costs, n_runs=100)
            if md:
                result["mindeg_random"] = md
            if args.code in VNET_GATES:
                result["vnet_gates"] = VNET_GATES[args.code]

        safe_name = args.code.replace("/", "_")
        fpath = os.path.join(args.output, f"oracle_{safe_name}.json")
        with open(fpath, "w") as f:
            json.dump(result, f, indent=2, default=str)

        if "error" not in result:
            print(f"\n  MinDeg+Random: total={md['total_mean']}, cnot={md['cnot_mean']}, swap={md['swap_mean']}")
            ot = result.get('oracle_total', 'N/A')
            oc = result.get('oracle_cnot', 'N/A')
            os_ = result.get('oracle_swap', 'N/A')
            print(f"  Oracle:        total={ot}, cnot={oc}, swap={os_}")
            if "vnet_gates" in result:
                vn = result["vnet_gates"]
                gap = (vn - ot) / max(ot, 1) * 100
                print(f"  V-Net:         {vn}  (gap to oracle: {gap:.1f}%)")
        print(f"\nSaved to {fpath}")
        return

    parser.print_help()


def print_oracle_table(all_results):
    """Cross-code oracle comparison table with CNOT/SWAP decomposition."""
    print(f"\n{'='*120}")
    print(f"ORACLE vs MinDeg vs V-Net COMPARISON (with CNOT/SWAP decomposition)")
    print(f"{'='*120}")
    print(f"\n{'Code':<35} {'Method':<10} {'Total':>6} {'CNOT':>6} {'SWAP':>6} {'SWAP%':>6} "
          f"{'MinDeg':>7} {'V-Net':>6} {'V→O%':>6}")
    print(f"{'':35} {'':10} {'(best)':>6} {'':>6} {'':>6} {'':>6} "
          f"{'(mean)':>7} {'':>6} {'':>6}")
    print("-" * 120)

    for code_name in ALL_CODES:
        r = all_results.get(code_name, {})
        if "error" in r:
            print(f"  {code_name:<33}  ERROR: {r['error']}")
            continue

        method = r.get("method", "?")
        ot = r.get("oracle_total", "N/A")
        oc = r.get("oracle_cnot", "N/A")
        os_ = r.get("oracle_swap", "N/A")
        md = r.get("mindeg_random", {})
        md_total = md.get("total_mean", "N/A") if md else "N/A"
        vn = r.get("vnet_gates", "N/A")

        # SWAP%
        if isinstance(ot, (int, float)) and isinstance(os_, (int, float)) and ot > 0:
            swap_pct = f"{os_ / ot * 100:.0f}%"
        else:
            swap_pct = "N/A"

        vnet_oracle_gap = ""
        if isinstance(ot, (int, float)) and isinstance(vn, (int, float)) and ot > 0:
            vnet_oracle_gap = f"{(vn - ot) / ot * 100:.1f}%"

        print(f"  {code_name:<33} {method:<10} {str(ot):>6} {str(oc):>6} "
              f"{str(os_):>6} {swap_pct:>6} {str(md_total):>7} "
              f"{str(vn):>6} {vnet_oracle_gap:>6}")

    print("-" * 120)


if __name__ == "__main__":
    main()
