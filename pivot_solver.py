"""
Universal CSS Code Gate Synthesis Tool
========================================
Input: any CSS code (from registry or custom stabilizer matrix)
Pipeline: profile -> MinDeg baseline -> tie analysis -> V-Net (if beneficial) -> report

Usage:
  python pivot_solver.py --code 25_1_5_Rotated_Surface_Logical_0
  python pivot_solver.py --code 25_1_5_Rotated_Surface_Logical_0 --train-vnet
  python pivot_solver.py --code 7_1_3_Steane_Code
  python pivot_solver.py --topology grid:5 --code 25_1_5_Rotated_Surface_Logical_0
  python pivot_solver.py --list
"""

import argparse
import json
import itertools
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from quantum_mcts import get_grid_edges, split_css_stabilizers
from quantum_registry import QuantumCodeRegistry
from quantum_synthesizer import HeuristicRolloutSolver


# ============================================================================
# Profile
# ============================================================================

def profile_code(solver, init_matrix, n_runs=200):
    """Run random elimination and collect gate count + routing statistics."""
    gate_counts = []
    elim_steps_list = []
    swap_ratios = []   # fraction of CNOTs requiring routing (non-adjacent)
    gate_inflations = []  # total_gates / raw_cnots (1.0 = no SWAP overhead, >1 = SWAP cost)

    for run in range(n_runs):
        random.seed(run)
        np.random.seed(run)
        m = init_matrix.copy()
        rows, cols = m.shape
        gates = []
        used = set()
        elim_steps = 0
        elim_routed = 0   # count of CNOTs that needed routing
        elim_direct = 0   # count of direct (adjacent) CNOTs

        for row in range(rows):
            if not np.any(m[row]):
                continue
            avail = [c for c in range(cols) if m[row, c] == 1 and c not in used]
            if not avail:
                # Dependent row — all columns in used set
                nz_cols = set(np.where(m[row] == 1)[0])
                if nz_cols.issubset(used):
                    continue
                break  # real failure, abandon this run
            pc = random.choice(avail)
            used.add(pc)
            elim_steps += 1
            for t in [c for c in range(cols) if c != pc and m[row, c] == 1]:
                m[:, t] ^= m[:, pc]
                if solver.graph.has_edge(pc, t):
                    elim_direct += 1
                else:
                    elim_routed += 1
                gates.extend(solver._route_cnot(pc, t))

        if elim_steps == 0:
            continue

        total_gates = len(gates)
        total_cnots = elim_direct + elim_routed
        gate_counts.append(total_gates)
        elim_steps_list.append(elim_steps)
        swap_ratios.append(elim_routed / max(total_cnots, 1))
        gate_inflations.append(total_gates / max(total_cnots, 1))  # SWAP inflation: gates per raw CNOT

    if not gate_counts:
        return {"error": "No valid runs"}

    return {
        "n_runs": len(gate_counts),
        "mean_gates": np.mean(gate_counts),
        "std_gates": np.std(gate_counts),
        "min_gates": np.min(gate_counts),
        "max_gates": np.max(gate_counts),
        "mean_elim_steps": np.mean(elim_steps_list),
        "routed_cnot_ratio": np.mean(swap_ratios),    # fraction of CNOTs needing routing
        "routed_cnot_percent": np.mean(swap_ratios) * 100,
        "gate_inflation": np.mean(gate_inflations),   # avg gates per elimination step
    }


# ============================================================================
# MinDeg Solver
# ============================================================================

def matrix_to_vector(m):
    """Flatten matrix + engineered features for V-Net input."""
    rows, cols = m.shape
    flat = m.flatten().astype(np.float32)
    all_deg = [int(np.sum(m[:, c])) for c in range(cols)]
    row_deg = [int(np.sum(m[r])) for r in range(rows)]
    feats = np.array([
        int(np.sum(m)),
        np.mean(all_deg),
        np.std(all_deg) if len(all_deg) > 1 else 0,
        max(all_deg),
        min(all_deg),
        sum(1 for d in all_deg if d == 1),
        sum(1 for d in all_deg if d == 2),
        sum(1 for d in all_deg if d >= 3),
        np.mean(row_deg),
        max(row_deg),
        int(np.sum([1 for r in range(rows) if np.sum(m[r]) > 1])),
    ], dtype=np.float32)
    return np.concatenate([flat, feats])


class MinDegRouter(HeuristicRolloutSolver):
    """MinDeg pivot selection with optional V-Net for Step 0 tie-breaking."""

    def __init__(self, topo_edges, num_qubits, vnet=None, device="cpu"):
        super().__init__(topo_edges, num_qubits)
        self.vnet = vnet
        self.device = device

    def solve(self, matrix, seed=0, tie_strategy="random"):
        """Run MinDeg Gaussian elimination.
        
        tie_strategy: "random" | "first" | "vnet"
        
        Handles degenerate matrices (e.g. Bicycle codes) by skipping
        dependent rows that have no unique pivot column available.
        Only independent rows (those with assigned pivots) are gate-output.
        """
        random.seed(seed)
        np.random.seed(seed)
        m = matrix.copy()
        rows, cols = m.shape
        gates = []
        used = set()
        pivoted_rows = set()  # rows that got a unique pivot

        for row in range(rows):
            if not np.any(m[row]):
                continue
            avail = [c for c in range(cols) if m[row, c] == 1 and c not in used]

            if not avail:
                nz_cols = set(np.where(m[row] == 1)[0])
                if nz_cols.issubset(used):
                    continue  # dependent row — skip
                return None  # real failure

            col_weights = {c: int(np.sum(m[:, c])) for c in avail}
            min_w = min(col_weights.values())
            ties = sorted([c for c, w in col_weights.items() if w == min_w])

            if row == 0 and len(ties) > 1 and tie_strategy == "vnet" and self.vnet is not None:
                pc = self._vnet_pick(m, ties, row)
            elif tie_strategy == "first":
                pc = ties[0]
            else:
                pc = random.choice(ties)

            used.add(pc)
            pivoted_rows.add(row)
            for t in [c for c in range(cols) if c != pc and m[row, c] == 1]:
                m[:, t] ^= m[:, pc]
                gates.extend(self._route_cnot(pc, t))

        # Verify: independent rows must have exactly one 1 (their pivot)
        for r in range(rows):
            if r not in pivoted_rows:
                continue  # dependent row — not our problem
            if len(np.where(m[r] == 1)[0]) != 1:
                return None
        return gates

    def _vnet_pick(self, m, ties, row):
        """Score each candidate column by V-Net on post-pivot state."""
        best_col = ties[0]
        best_score = float("inf")
        for col in ties:
            sim = m.copy()
            for t in [c for c in range(m.shape[1]) if c != col and sim[row, c] == 1]:
                sim[:, t] ^= sim[:, col]
            vec = matrix_to_vector(sim)
            with torch.no_grad():
                score = self.vnet(
                    torch.tensor(vec, dtype=torch.float32).to(self.device)
                ).item()
            if score < best_score:
                best_score = score
                best_col = col
        return best_col


# ============================================================================
# Tie Analyzer
# ============================================================================

def analyze_ties(solver, init_matrix, n_rollouts=200):
    """Measure Step 0 tie spread: how much does choosing different tied columns matter?"""
    m = init_matrix.copy()
    rows, cols = m.shape
    avail = [c for c in range(cols) if m[0, c] == 1]
    cw = {c: int(np.sum(m[:, c])) for c in avail}
    min_w = min(cw.values())
    ties = sorted([c for c, w in cw.items() if w == min_w])

    if len(ties) <= 1:
        return {"n_ties": len(ties), "has_decision": False,
                "message": "No tie at Step 0",
                "verdict": "V-Net not needed (no ties)"}

    # For each tied column, run many random continuations
    col_results = {}
    for col in ties:
        vals = []
        for seed in range(n_rollouts):
            random.seed(seed)
            np.random.seed(seed)
            sim = m.copy()
            used = set()
            gates = []
            # Apply pivot for this column
            used.add(col)
            for t in [c for c in range(cols) if c != col and sim[0, c] == 1]:
                sim[:, t] ^= sim[:, col]
                gates.extend(solver._route_cnot(col, t))

            # Continue with random pivots
            for row in range(1, rows):
                if not np.any(sim[row]):
                    continue
                avail2 = [c for c in range(cols) if sim[row, c] == 1 and c not in used]
                if not avail2:
                    nz_cols = set(np.where(sim[row] == 1)[0])
                    if nz_cols.issubset(used):
                        continue  # dependent row
                    break
                pc = random.choice(avail2)
                used.add(pc)
                for t in [c for c in range(cols) if c != pc and sim[row, c] == 1]:
                    sim[:, t] ^= sim[:, pc]
                    gates.extend(solver._route_cnot(pc, t))
            vals.append(len(gates))

        col_results[col] = {
            "mean": np.mean(vals),
            "std": np.std(vals),
            "min": np.min(vals),
            "max": np.max(vals),
            "col_degree": cw[col],
        }

    means = [r["mean"] for r in col_results.values()]
    spread = max(means) - min(means)
    spread_pct = (spread / np.mean(means)) * 100

    return {
        "n_ties": len(ties),
        "has_decision": True,
        "tie_cols": ties,
        "col_results": {str(k): v for k, v in col_results.items()},
        "spread": spread,
        "spread_pct": spread_pct,
        "verdict": "V-Net recommended" if spread_pct > 5 else "V-Net not needed",
    }


# ============================================================================
# V-Net Training
# ============================================================================

class PivotVNet(nn.Module):
    """MLP for predicting final gate count from post-pivot matrix state."""

    def __init__(self, input_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, hidden // 4),
            nn.ReLU(),
            nn.Linear(hidden // 4, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DataCollector(HeuristicRolloutSolver):
    """Collect (post-pivot state, final_cost) pairs via random elimination."""

    def run_and_collect(self, matrix):
        m = matrix.copy()
        rows, cols = m.shape
        gates = []
        used = set()
        samples = []
        pivoted_rows = set()

        for row in range(rows):
            if not np.any(m[row]):
                continue
            avail = [c for c in range(cols) if m[row, c] == 1 and c not in used]
            if not avail:
                nz_cols = set(np.where(m[row] == 1)[0])
                if nz_cols.issubset(used):
                    continue
                return None, []
            pc = random.choice(avail)
            used.add(pc)
            pivoted_rows.add(row)
            for t in [c for c in range(cols) if c != pc and m[row, c] == 1]:
                m[:, t] ^= m[:, pc]
                gates.extend(self._route_cnot(pc, t))
            samples.append(matrix_to_vector(m.copy()))

        for r in range(rows):
            if r not in pivoted_rows:
                continue
            if len(np.where(m[r] == 1)[0]) > 1:
                return None, []
        return len(gates), samples


def train_vnet(X, y, epochs=150, batch_size=128, verbose=True):
    """Train pivot V-Net, return model and metrics."""
    input_dim = X.shape[1]
    model = PivotVNet(input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 50, 0.5)
    loss_fn = nn.MSELoss()

    n = len(X)
    indices = np.arange(n)
    best_loss = float("inf")
    final_r2 = 0

    for epoch in range(epochs):
        np.random.shuffle(indices)
        total_loss = 0.0
        batches = 0

        for start in range(0, n, batch_size):
            batch_idx = indices[start:start + batch_size]
            xb = torch.tensor(X[batch_idx], dtype=torch.float32)
            yb = torch.tensor(y[batch_idx], dtype=torch.float32)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1

        scheduler.step()
        avg_loss = total_loss / max(batches, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss

        if verbose and (epoch + 1) % 50 == 0:
            with torch.no_grad():
                all_pred = model(torch.tensor(X, dtype=torch.float32)).numpy()
                mae = np.mean(np.abs(all_pred - y))
                final_r2 = 1 - np.sum((y - all_pred) ** 2) / np.sum(
                    (y - np.mean(y)) ** 2
                )
            print(f"    epoch {epoch+1:3d}: loss={avg_loss:.1f} MAE={mae:.1f} "
                  f"R2={final_r2:.3f}")

    model.eval()
    with torch.no_grad():
        all_pred = model(torch.tensor(X, dtype=torch.float32)).numpy()
        final_r2 = 1 - np.sum((y - all_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
    return model, final_r2


# ============================================================================
# Main Pipeline
# ============================================================================

def parse_topology(topo_spec, num_qubits):
    """Parse topology specification into edge list.
    
    topo_spec formats:
      None / "auto"           → auto-detect from code name
      "grid:N" / "grid:NxM"   → N×M (or N×N) grid
      "all-to-all"            → complete graph
      "file:path.json"        → load edge list from JSON file
    """
    if topo_spec is None or topo_spec == "auto":
        return None  # caller should auto-detect

    topo_spec = topo_spec.lower().strip()

    if topo_spec == "all-to-all":
        edges = list(itertools.combinations(range(num_qubits), 2))
        return edges, "all-to-all"

    if topo_spec.startswith("grid:"):
        dims = topo_spec[5:]
        if "x" in dims:
            n, m = map(int, dims.split("x"))
        else:
            n = m = int(dims)
        if n * m != num_qubits:
            raise ValueError(
                f"Grid {n}x{m}={n*m} qubits doesn't match code {num_qubits} qubits"
            )
        return get_grid_edges(n), f"grid({n}x{m})"

    if topo_spec.startswith("bb-torus:"):
        dims = topo_spec[9:]
        if "x" in dims:
            l, m = map(int, dims.split("x"))
        else:
            l = m = int(dims)
        if 2 * l * m != num_qubits:
            raise ValueError(
                f"BB-torus {l}x{m}={2*l*m} qubits doesn't match code {num_qubits}"
            )
        return get_bb_torus_edges(l, m), f"bb-torus({l}x{m})"

    if topo_spec.startswith("file:"):
        path = topo_spec[5:]
        with open(path) as f:
            edges = json.load(f)
        # edges can be [[a,b], ...] or {"edges": [[a,b], ...]}
        if isinstance(edges, dict):
            edges = edges.get("edges", [])
        return edges, f"custom ({path})"

    raise ValueError(
        f"Unknown topology: {topo_spec}. "
        f"Use 'auto', 'all-to-all', 'grid:N', 'bb-torus:LxM', or 'file:path.json'."
    )


def get_bb_torus_edges(l, m):
    """Generate BB code toric topology.
    
    BB codes have 2*l*m qubits laid out as a torus: l×m sites, 
    2 qubits per site (A-block and B-block). Each qubit connects
    to its same-site partner and to its +X, +Y neighbours (cyclic).
    
    Edge count: 5*l*m (avg degree 5).
    """
    num_sites = l * m
    edges = []
    
    for i in range(l):
        for j in range(m):
            a_idx = i * m + j                 # A-block qubit at (i,j)
            b_idx = num_sites + i * m + j     # B-block qubit at (i,j)
            
            # Intra-site: A ↔ B
            edges.append((a_idx, b_idx))
            
            # +X neighbour (cyclic in l-direction)
            i_next = (i + 1) % l
            a_x = i_next * m + j
            b_x = num_sites + i_next * m + j
            edges.append((a_idx, a_x))
            edges.append((b_idx, b_x))
            
            # +Y neighbour (cyclic in m-direction)
            j_next = (j + 1) % m
            a_y = i * m + j_next
            b_y = num_sites + i * m + j_next
            edges.append((a_idx, a_y))
            edges.append((b_idx, b_y))
    
    return edges


def get_topology(code_name, num_qubits):
    """Auto-detect topology from code name when no --topology flag given."""
    name = code_name.lower()
    
    if "rotated_surface" in name or "surface" in name:
        parts = code_name.split("_")
        for p in parts:
            if p.isdigit() and int(p) > 1:
                d = int(p)
                if d * d == num_qubits:
                    return get_grid_edges(d), f"grid({d}x{d})"
        d = int(np.sqrt(num_qubits))
        return get_grid_edges(d), f"grid({d}x{d})"
    
    if "bb_code" in name:
        # BB codes: l=m=6 for n=72, l=6,m=12 for n=144
        if num_qubits == 72:
            return get_bb_torus_edges(6, 6), "bb-torus(6x6)"
        elif num_qubits == 144:
            return get_bb_torus_edges(6, 12), "bb-torus(6x12)"
        else:
            # Fallback: try to factor into l×m where l*m = n/2
            half = num_qubits // 2
            d = int(np.sqrt(half))
            if d * d == half:
                return get_bb_torus_edges(d, d), f"bb-torus({d}x{d})"
            return get_bb_torus_edges(half, 1), f"bb-torus({half}x1)"
    
    if "gross_code" in name:
        # Gross 144 = BB code with l=6, m=12
        return get_bb_torus_edges(6, 12), "bb-torus(6x12)"
    
    # All-to-all for Steane, Reed-Muller, Hamming etc.
    edges = list(itertools.combinations(range(num_qubits), 2))
    return edges, "all-to-all"


def run_pipeline(code_name, train_vn=False, n_compare=500, verbose=True,
                 topology_spec=None):
    """Full pipeline for a single CSS code.
    
    Args:
        code_name: code identifier in QuantumCodeRegistry
        train_vn: whether to train V-Net if beneficial
        n_compare: number of evaluation runs
        verbose: print progress
        topology_spec: None for auto-detect, or "grid:5", "all-to-all", "file:path.json"
    """

    # ---- Load code ----
    t0 = time.time()
    config = QuantumCodeRegistry.get_code(code_name)
    x_stabs, _ = split_css_stabilizers(config["stabs"])
    if not x_stabs:
        raise ValueError(f"Code {code_name} has no X-stabilizers (not a valid CSS code)")
    num_qubits = max(int(p.strip()[1:]) for s in x_stabs for p in s.split("*")) + 1

    init = np.zeros((len(x_stabs), num_qubits), dtype=int)
    for i, s in enumerate(x_stabs):
        for p in s.split("*"):
            init[i, int(p.strip()[1:])] = 1

    # Use topology override or auto-detect
    parsed = parse_topology(topology_spec, num_qubits)
    if parsed is not None:
        topo_edges, topo_name = parsed
    else:
        topo_edges, topo_name = get_topology(code_name, num_qubits)

    if verbose:
        print(f"Code: {code_name}")
        print(f"  Qubits: {num_qubits}, Stabilizers: {len(x_stabs)}")
        print(f"  Topology: {topo_name}")

    router = MinDegRouter(topo_edges, num_qubits)

    # ---- Step 1: Profile ----
    if verbose:
        print(f"\n1. Profiling (200 random runs)...")
    t1 = time.time()
    prof = profile_code(router, init, n_runs=200)
    if verbose:
        print(f"   Mean gates: {prof['mean_gates']:.0f} +/- {prof['std_gates']:.0f}")
        print(f"   Range: [{prof['min_gates']}, {prof['max_gates']}]")
        print(f"   Routed CNOTs: {prof['routed_cnot_percent']:.0f}% ({prof['gate_inflation']:.1f}x gate inflation)")
        print(f"   Time: {time.time()-t1:.1f}s")

    # ---- Step 2: MinDeg baseline ----
    if verbose:
        print(f"\n2. MinDeg baseline ({n_compare} runs)...")
    t1 = time.time()
    rand_vals = []
    for i in range(n_compare):
        g = router.solve(init.copy(), seed=i, tie_strategy="random")
        if g is not None:
            rand_vals.append(len(g))

        if verbose and (i + 1) % 200 == 0:
            print(f"   {i+1}/{n_compare}...")
    if verbose:
        print(f"   MinDeg+Random: mean={np.mean(rand_vals):.0f} "
              f"std={np.std(rand_vals):.0f} best={np.min(rand_vals)} "
              f"[{time.time()-t1:.1f}s]")

    # ---- Step 3: Tie analysis ----
    if verbose:
        print(f"\n3. Step 0 tie analysis (200 rollouts per candidate)...")
    t1 = time.time()
    tie_info = analyze_ties(router, init, n_rollouts=200)
    if verbose:
        if tie_info["has_decision"]:
            print(f"   {tie_info['n_ties']} tied columns at Step 0:")
            for col_str, r in tie_info["col_results"].items():
                print(f"     col{col_str}: mean={r['mean']:.0f} std={r['std']:.0f} "
                      f"min={r['min']} max={r['max']} (deg={r['col_degree']})")
            print(f"   Spread: {tie_info['spread']:.0f} gates "
                  f"({tie_info['spread_pct']:.1f}%)")
        else:
            print(f"   {tie_info['message']}")
        print(f"   Verdict: {tie_info['verdict']}")
        print(f"   Time: {time.time()-t1:.1f}s")

    # ---- Step 4: V-Net training (optional) ----
    vnet = None
    vnet_metrics = {}
    if train_vn and tie_info["has_decision"] and tie_info["spread_pct"] > 5:
        if verbose:
            print(f"\n4. Training V-Net for tie-breaking...")
        t1 = time.time()

        collector = DataCollector(topo_edges, num_qubits)
        X_list, y_list = [], []
        n_samples = 3000

        if verbose:
            print(f"   Collecting {n_samples} random runs...")
        for i in range(n_samples):
            random.seed(i)
            np.random.seed(i)
            cost, samples = collector.run_and_collect(init.copy())
            if cost is not None and samples:
                for vec in samples:
                    X_list.append(vec)
                    y_list.append(float(cost))

        X = np.stack(X_list)
        y = np.array(y_list, dtype=np.float32)
        if verbose:
            print(f"   {len(X)} samples, input dim={X.shape[1]}")
            print(f"   y: mean={np.mean(y):.0f} std={np.std(y):.0f} "
                  f"min={np.min(y):.0f} max={np.max(y):.0f}")

        if verbose:
            print(f"   Training...")
        vnet, r2 = train_vnet(X, y, epochs=150, verbose=verbose)
        vnet_metrics = {"r2": r2, "n_samples": len(X)}
        if verbose:
            print(f"   Final R2={r2:.3f}, time={time.time()-t1:.1f}s")

        # Save model
        os.makedirs("checkpoints", exist_ok=True)
        save_path = f"checkpoints/{code_name}_vnet.pt"
        torch.save(
            {"model": vnet.state_dict(), "input_dim": X.shape[1], "r2": r2},
            save_path,
        )
        if verbose:
            print(f"   Saved to {save_path}")

    elif train_vn:
        if verbose:
            print(f"\n4. Skipping V-Net training: {tie_info.get('verdict', 'not applicable')}")

    # ---- Step 5: V-Net evaluation (if trained) ----
    vn_vals = []
    if vnet is not None:
        if verbose:
            print(f"\n5. Evaluating MinDeg+V-Net ({n_compare} runs)...")
        t1 = time.time()
        router_vn = MinDegRouter(topo_edges, num_qubits, vnet=vnet)
        for i in range(n_compare):
            random.seed(i)
            np.random.seed(i)
            g = router_vn.solve(init.copy(), seed=i, tie_strategy="vnet")
            if g is not None:
                vn_vals.append(len(g))
            if verbose and (i + 1) % 200 == 0:
                print(f"   {i+1}/{n_compare}...")
        if verbose:
            print(f"   MinDeg+V-Net: mean={np.mean(vn_vals):.0f} "
                  f"std={np.std(vn_vals):.0f} best={np.min(vn_vals)} "
                  f"[{time.time()-t1:.1f}s]")

    # ---- Final report ----
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"FINAL REPORT: {code_name}")
    print(f"{'='*60}")
    print(f"{'Strategy':<30} {'Mean':>8} {'Std':>8} {'Best':>8}")
    print(f"{'-'*60}")
    print(f"{'Random pivot (profile)':<30} {prof['mean_gates']:>8.0f} "
          f"{prof['std_gates']:>8.0f} {prof['min_gates']:>8.0f}")
    print(f"{'MinDeg + RandomTie':<30} {np.mean(rand_vals):>8.0f} "
          f"{np.std(rand_vals):>8.0f} {np.min(rand_vals):>8.0f}")
    if vn_vals:
        imp = np.mean(rand_vals) - np.mean(vn_vals)
        print(f"{'MinDeg + V-Net':<30} {np.mean(vn_vals):>8.0f} "
              f"{np.std(vn_vals):>8.0f} {np.min(vn_vals):>8.0f}")
        imp_pct = imp / np.mean(rand_vals) * 100
        print(f"{'  -> Improvement':<30} {imp:>+8.0f} ({imp_pct:+.1f}%)")
    else:
        print(f"{'MinDeg + V-Net':<30} {'(not trained)':>26}")

    print(f"\n  Topology: {topo_name}")
    print(f"  Routed CNOTs: {prof['routed_cnot_percent']:.0f}% ({prof['gate_inflation']:.1f}x inflation)")
    print(f"  Step 0 ties: {tie_info.get('n_ties', 0)}, "
          f"spread: {tie_info.get('spread', 0):.0f} gates")
    if vnet_metrics:
        print(f"  V-Net R2: {vnet_metrics['r2']:.3f} "
              f"({vnet_metrics['n_samples']} samples)")
    print(f"  Total time: {elapsed:.1f}s")
    print()

    return {
        "code": code_name,
        "profile": prof,
        "min_deg_random": {
            "mean": float(np.mean(rand_vals)),
            "std": float(np.std(rand_vals)),
            "best": int(np.min(rand_vals)),
        },
        "tie_analysis": tie_info,
        "vnet_metrics": vnet_metrics,
        "min_deg_vnet": {
            "mean": float(np.mean(vn_vals)) if vn_vals else None,
            "std": float(np.std(vn_vals)) if vn_vals else None,
            "best": int(np.min(vn_vals)) if vn_vals else None,
        } if vn_vals else None,
        "elapsed_s": elapsed,
    }


# ============================================================================
# CLI
# ============================================================================

def list_codes():
    """Return known CSS codes from registry."""
    return [
        "7_1_3_Steane_Code",
        "15_1_3_Reed_Muller_Code",
        "15_7_3_Hamming_Code",
        "9_1_3_Rotated_Surface_Logical_0",
        "25_1_5_Rotated_Surface_Logical_0",
        "72_12_6_BB_Code",
        "144_12_12_Gross_Code",
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Universal CSS Code Gate Synthesis Tool"
    )
    parser.add_argument(
        "--code", type=str, required=True, help="Code name (e.g. 7_1_3_Steane_Code)"
    )
    parser.add_argument(
        "--train-vnet",
        action="store_true",
        help="Train V-Net for tie-breaking if beneficial",
    )
    parser.add_argument(
        "--n-compare", type=int, default=500, help="Number of evaluation runs (default: 500)"
    )
    parser.add_argument(
        "--topology", type=str, default=None,
        help="Topology: auto (default), all-to-all, grid:N, or file:path.json"
    )
    parser.add_argument(
        "--list", action="store_true", help="List available CSS codes and exit"
    )

    args = parser.parse_args()

    if args.list:
        codes = list_codes()
        print("Available CSS codes:")
        for c in codes:
            print(f"  {c}")
        print("\nTopology flags: --topology auto | all-to-all | grid:5 | file:edges.json")
        return

    run_pipeline(args.code, train_vn=args.train_vnet, n_compare=args.n_compare,
                 topology_spec=args.topology)


if __name__ == "__main__":
    main()
