"""
Phase 3: Learning to Rank Tie-Breaking Decisions.

MinDeg 生成候选 → Value Net 排序 → Beam Search 跨步搜索。

设计要点（基于 advisor 反馈）：
- 标签用 Monte Carlo 平均（N=10 rollouts per pivot），避免单次噪声
- 预测 advantage（mean_tie_cost - cost），非绝对 gate count
- 输入用 per-column 特征（degree, fillin, targets），非 onehot
- 先验证 Top-1/3 ranking accuracy，再做 Beam Search
- 主战场：BB 90（Oracle gap 68%）

用法:
  python tie_rank_value_net.py --code 90_10_10_BB_Code --stage all
  python tie_rank_value_net.py --code 90_10_10_BB_Code --stage data
  python tie_rank_value_net.py --code 90_10_10_BB_Code --stage train
  python tie_rank_value_net.py --code 90_10_10_BB_Code --stage eval
"""

import argparse
import itertools
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from oracle_search import (
    precompute_pair_costs, mindeg_ties, apply_pivot,
    get_topology, parse_topology_spec,
)
from quantum_registry import QuantumCodeRegistry
from quantum_mcts import split_css_stabilizers


# ============================================================================
# Feature Extraction
# ============================================================================

def extract_pivot_features(matrix, row, pivot_col):
    """Extract per-column features for ranking.
    
    Returns a numpy vector combining:
      - Global state features
      - Per-column features specific to this pivot
    """
    n_rows, n_cols = matrix.shape

    # --- Global state ---
    total_nz = int(np.sum(matrix))
    col_degrees = np.array([int(np.sum(matrix[:, c])) for c in range(n_cols)])
    row_degrees = np.array([int(np.sum(matrix[r])) for r in range(n_rows)])

    global_feats = np.array([
        total_nz,
        np.mean(col_degrees),
        np.std(col_degrees) if n_cols > 1 else 0,
        np.max(col_degrees),
        np.min(col_degrees),
        np.mean(row_degrees),
        np.std(row_degrees) if n_rows > 1 else 0,
        np.max(row_degrees),
    ], dtype=np.float32)

    # --- Per-pivot features ---
    pivot_deg = int(col_degrees[pivot_col])

    # Neighbor degree: avg degree of columns that share a row with pivot_col
    neighbor_cols = set()
    for r in range(n_rows):
        if matrix[r, pivot_col] == 1:
            for c in range(n_cols):
                if c != pivot_col and matrix[r, c] == 1:
                    neighbor_cols.add(c)
    avg_neighbor_deg = (np.mean([col_degrees[c] for c in neighbor_cols])
                        if neighbor_cols else pivot_deg)

    # Number of targets in this row
    n_targets = sum(1 for c in range(n_cols)
                    if c != pivot_col and matrix[row, c] == 1)

    # Fill-in estimate: if we apply this pivot, how many new 1s appear?
    # Quick estimate: for each target column t where matrix[row,t]=1,
    # new 1s = sum(overlap of column t with ~column pc)
    fillin_est = 0
    if n_targets > 0:
        fillin_est = sum(
            int(np.sum(matrix[:, t] & ~matrix[:, pivot_col]))
            for t in range(n_cols)
            if t != pivot_col and matrix[row, t] == 1
        )

    # Is this Step 0?
    is_step0 = 1.0 if len([r for r in range(n_rows) if np.any(matrix[r])]) == n_rows else 0.0

    pivot_feats = np.array([
        float(pivot_deg),
        float(avg_neighbor_deg),
        float(n_targets),
        float(fillin_est),
        float(is_step0),
    ], dtype=np.float32)

    return np.concatenate([global_feats, pivot_feats])


# ============================================================================
# Data Generation: (state, pivot, MC_advantage)
# ============================================================================

def generate_rank_data(init_matrix, pair_costs, n_trajectories=1000,
                        n_rollouts_per_pivot=10, code_name=""):
    """Generate training data for pivot ranking.
    
    For each MinDeg trajectory, at every tie step:
      - Run N rollouts for each tie candidate
      - Compute advantage = mean_tie_cost - cost(pivot)
      - Record (state_features, advantage)
    
    Returns list of (features_array, advantage_float).
    """
    rows, cols = init_matrix.shape
    data = []
    total_candidates = 0
    all_advantages = []

    print(f"\nGenerating ranking data from {n_trajectories} trajectories...", flush=True)
    t0 = time.time()

    for traj_i in range(n_trajectories):
        seed = traj_i
        random.seed(seed)
        np.random.seed(seed)

        m = init_matrix.copy()
        used = set()
        step = 0

        for row in range(rows):
            if not np.any(m[row]):
                continue
            ties = mindeg_ties(m, row, used)
            if ties is None:
                break
            if not ties:
                continue

            # Only record tie steps
            if len(ties) <= 1:
                pc, _ = ties[0]
                used.add(pc)
                _ = apply_pivot(m, row, pc, pair_costs)
                step += 1
                continue

            # --- Evaluate each tie candidate via Monte Carlo ---
            pivot_costs = {}
            for pc, _ in ties:
                costs = []
                for rollout_i in range(n_rollouts_per_pivot):
                    m2 = m.copy()
                    used2 = used.copy()
                    total = 0
                    # Apply pivot
                    result = apply_pivot(m2, row, pc, pair_costs)
                    if result is None:
                        continue
                    c_added, s_added, t_added = result
                    total += t_added
                    used2.add(pc)

                    # Rollout: random MinDeg for remaining rows
                    for r2 in range(row + 1, rows):
                        if not np.any(m2[r2]):
                            continue
                        ties2 = mindeg_ties(m2, r2, used2)
                        if ties2 is None or not ties2:
                            continue
                        pc2, _ = random.choice(ties2)
                        used2.add(pc2)
                        result2 = apply_pivot(m2, r2, pc2, pair_costs)
                        if result2 is None:
                            break
                        total += result2[2]
                    costs.append(total)

                if costs:
                    pivot_costs[pc] = np.mean(costs)

            if len(pivot_costs) <= 1:
                # If only one pivot evaluated, skip this tie step
                pc = random.choice(ties)[0]
                used.add(pc)
                _ = apply_pivot(m, row, pc, pair_costs)
                step += 1
                continue

            # Compute advantage: positive = better than average tie candidate
            mean_tie_cost = np.mean(list(pivot_costs.values()))
            for pc, mc_cost in pivot_costs.items():
                advantage = mean_tie_cost - mc_cost
                feats = extract_pivot_features(m, row, pc)
                data.append((feats, float(advantage)))
                total_candidates += 1
                all_advantages.append(advantage)

            # Pick one pivot (for this trajectory) and continue
            pc = random.choice(list(pivot_costs.keys()))
            used.add(pc)
            _ = apply_pivot(m, row, pc, pair_costs)
            step += 1

        if (traj_i + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"  [{traj_i+1}/{n_trajectories}] {len(data)} samples, "
                  f"avg advantage={np.mean(all_advantages):.1f} ({elapsed:.0f}s)",
                  flush=True)

    elapsed = time.time() - t0
    print(f"  Done: {len(data)} samples from {n_trajectories} trajectories "
          f"({elapsed:.0f}s)")
    print(f"  Advantage distribution: mean={np.mean(all_advantages):.2f}, "
          f"std={np.std(all_advantages):.2f}, "
          f"min={np.min(all_advantages):.1f}, max={np.max(all_advantages):.1f}")

    return data


# ============================================================================
# Model: Tie-Breaking Ranker
# ============================================================================

class TieRanker(nn.Module):
    """MLP that predicts advantage of a pivot candidate."""

    def __init__(self, input_dim, hidden_dims=(256, 128, 64)):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ============================================================================
# Training
# ============================================================================

def train_ranker(data, input_dim, epochs=100, batch_size=256,
                 lr=1e-3, device="cpu"):
    """Train the tie-breaking ranker."""
    X = np.array([d[0] for d in data], dtype=np.float32)
    y = np.array([d[1] for d in data], dtype=np.float32)

    # Normalize features
    x_mean = X.mean(axis=0)
    x_std = X.std(axis=0) + 1e-8
    X = (X - x_mean) / x_std

    # Train/val split
    n = len(data)
    n_train = int(n * 0.8)
    indices = np.random.permutation(n)
    X_train = torch.tensor(X[indices[:n_train]], device=device)
    y_train = torch.tensor(y[indices[:n_train]], device=device)
    X_val = torch.tensor(X[indices[n_train:]], device=device)
    y_val = torch.tensor(y[indices[n_train:]], device=device)

    model = TieRanker(input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None

    print(f"\nTraining ranker: {n_train} train, {n - n_train} val, "
          f"input_dim={input_dim}", flush=True)
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        # Mini-batch training
        perm = torch.randperm(n_train)
        total_loss = 0
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            pred = model(X_train[idx])
            loss = loss_fn(pred, y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)

        scheduler.step()
        train_loss = total_loss / n_train

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = loss_fn(val_pred, y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 20 == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch+1}/{epochs}: "
                  f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f} "
                  f"({elapsed:.0f}s)", flush=True)

    elapsed = time.time() - t0
    print(f"  Training done ({elapsed:.0f}s), best_val_loss={best_val_loss:.4f}")

    model.load_state_dict(best_state)
    return model, x_mean, x_std


# ============================================================================
# Evaluation: Ranking Accuracy
# ============================================================================

def evaluate_ranking(model, init_matrix, pair_costs, n_trajectories=100,
                     n_rollouts=10, x_mean=None, x_std=None, device="cpu"):
    """Evaluate Top-1 and Top-3 ranking accuracy on held-out trajectories."""
    rows, cols = init_matrix.shape
    model.eval()

    top1_correct = 0
    top3_correct = 0
    total_ties = 0
    step_breakdown = defaultdict(lambda: [0, 0, 0])  # step -> [total, top1, top3]

    for traj_i in range(n_trajectories):
        seed = 10000 + traj_i  # offset from training seeds
        random.seed(seed)
        np.random.seed(seed)

        m = init_matrix.copy()
        used = set()
        step = 0

        for row in range(rows):
            if not np.any(m[row]):
                continue
            ties = mindeg_ties(m, row, used)
            if ties is None:
                break
            if not ties:
                continue
            if len(ties) <= 1:
                pc, _ = ties[0]
                used.add(pc)
                _ = apply_pivot(m, row, pc, pair_costs)
                step += 1
                continue

            # Compute true MC advantage for each candidate
            true_advantages = {}
            for pc, _ in ties:
                costs = []
                for rollout_i in range(n_rollouts):
                    m2 = m.copy()
                    used2 = used.copy()
                    total = 0
                    result = apply_pivot(m2, row, pc, pair_costs)
                    if result is None:
                        continue
                    total += result[2]
                    used2.add(pc)
                    for r2 in range(row + 1, rows):
                        if not np.any(m2[r2]):
                            continue
                        ties2 = mindeg_ties(m2, r2, used2)
                        if ties2 is None or not ties2:
                            continue
                        pc2, _ = random.choice(ties2)
                        used2.add(pc2)
                        result2 = apply_pivot(m2, r2, pc2, pair_costs)
                        if result2 is None:
                            break
                        total += result2[2]
                    costs.append(total)
                if costs:
                    true_advantages[pc] = np.mean(costs)

            if len(true_advantages) <= 1:
                pc = random.choice(ties)[0]
                used.add(pc)
                _ = apply_pivot(m, row, pc, pair_costs)
                step += 1
                continue

            # Model predictions
            pred_advantages = {}
            for pc in true_advantages:
                feats = extract_pivot_features(m, row, pc)
                feats = (feats - x_mean) / (x_std + 1e-8)
                with torch.no_grad():
                    pred_advantages[pc] = -model(
                        torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
                    ).item()

            # Sort by model prediction (higher advantage = better)
            ranked = sorted(pred_advantages.items(), key=lambda x: x[1], reverse=True)
            true_best = min(true_advantages, key=true_advantages.get)

            total_ties += 1
            if ranked[0][0] == true_best:
                top1_correct += 1
            if true_best in [p for p, _ in ranked[:3]]:
                top3_correct += 1

            # Continue trajectory with random tie-breaking
            pc = random.choice(list(true_advantages.keys()))
            used.add(pc)
            _ = apply_pivot(m, row, pc, pair_costs)
            step += 1

    top1 = top1_correct / max(total_ties, 1) * 100
    top3 = top3_correct / max(total_ties, 1) * 100

    print(f"\nRanking Accuracy:")
    print(f"  Total tie steps evaluated: {total_ties}")
    print(f"  Top-1 accuracy: {top1_correct}/{total_ties} = {top1:.1f}%")
    print(f"  Top-3 accuracy: {top3_correct}/{total_ties} = {top3:.1f}%")

    return top1, top3


# ============================================================================
# Beam Search (only if Top-1 > threshold)
# ============================================================================

def beam_search_solve(init_matrix, pair_costs, model, x_mean, x_std,
                      beam_width=2, device="cpu"):
    """Beam search over MinDeg tie-breaking decisions, using Ranker model."""
    return _beam_search_generic(
        init_matrix, pair_costs, beam_width,
        scorer=lambda m, r, pc, _m, _xm, _xs: _rank_score(m, r, pc, _m, _xm, _xs),
        model=model, x_mean=x_mean, x_std=x_std, device=device)


def beam_search_random(init_matrix, pair_costs, beam_width=2):
    """Beam search with RANDOM tie-breaking (no model, no heuristic).
    
    This isolates the contribution of beam search itself from the Ranker.
    """
    return _beam_search_generic(
        init_matrix, pair_costs, beam_width,
        scorer=lambda *args, **kwargs: random.random(),
        model=None, x_mean=None, x_std=None, device="cpu")


def beam_search_fillin(init_matrix, pair_costs, beam_width=2):
    """Beam search using fill-in estimate as the sole ranking signal.
    
    Score = -fillin_est (lower fill-in → higher score).
    This isolates fillin_est contribution from the full 13-dim Ranker.
    """
    return _beam_search_generic(
        init_matrix, pair_costs, beam_width,
        scorer=lambda m, r, pc, *args: -extract_pivot_features(m, r, pc)[12],  # fillin_est is index 12
        model=None, x_mean=None, x_std=None, device="cpu")


def _rank_score(matrix, row, pc, model, x_mean, x_std, device):
    """Ranker model scoring helper."""
    feats = extract_pivot_features(matrix, row, pc)
    feats = (feats - x_mean) / (x_std + 1e-8)
    with torch.no_grad():
        return model(
            torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
        ).item()


def _beam_search_generic(init_matrix, pair_costs, beam_width, scorer,
                         model=None, x_mean=None, x_std=None, device="cpu"):
    """Generic beam search. scorer(m, row, pc, model, x_mean, x_std, device) -> float."""
    rows, cols = init_matrix.shape

    # Each beam state: (matrix, row, used_frozenset, total_gates, accumulated_score)
    beams = [(init_matrix.copy(), 0, frozenset(), 0, 0.0)]

    for row in range(rows):
        if not beams:
            break

        candidates = []

        for m_state, r, used_set, gates, score in beams:
            while r < rows and not np.any(m_state[r]):
                r += 1
            if r >= rows:
                candidates.append((m_state, rows, used_set, gates, score))
                continue

            ties = mindeg_ties(m_state, r, used_set)
            if ties is None:
                continue
            if not ties:
                candidates.append((m_state, r + 1, used_set, gates, score))
                continue

            for pc, _ in ties:
                m2 = m_state.copy()
                result = apply_pivot(m2, r, pc, pair_costs)
                if result is None:
                    continue
                c_added, s_added, t_added = result
                pred = scorer(m_state, r, pc, model, x_mean, x_std, device)
                candidates.append((
                    m2, r + 1,
                    frozenset(used_set | {pc}),
                    gates + t_added,
                    score + pred
                ))

        candidates.sort(key=lambda x: x[4], reverse=True)
        beams = []
        seen_keys = set()
        for cand in candidates:
            key = (cand[1], cand[2], hash(cand[0].tobytes()))
            if key not in seen_keys:
                seen_keys.add(key)
                beams.append(cand)
            if len(beams) >= beam_width:
                break

    best_gates = float("inf")
    for _, _, _, gates, _ in beams:
        if gates < best_gates:
            best_gates = gates

    return int(best_gates) if best_gates != float("inf") else None


# ============================================================================
# Main Pipeline
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Tie-Breaking Ranker: learn to rank MinDeg tie candidates")
    parser.add_argument("--code", type=str, default="90_10_10_BB_Code",
                        help="Code name (default: 90_10_10_BB_Code)")
    parser.add_argument("--topology", type=str, default=None,
                        help="Topology override (auto-detect if omitted)")
    parser.add_argument("--stage", type=str, default="all",
                        choices=["data", "train", "eval", "beam", "beam-random", "beam-fillin", "all"],
                        help="Pipeline stage")
    parser.add_argument("--trajectories", type=int, default=1000,
                        help="Number of training trajectories")
    parser.add_argument("--rollouts", type=int, default=10,
                        help="Monte Carlo rollouts per pivot")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Training epochs")
    parser.add_argument("--beam", type=int, default=2,
                        help="Beam width for search")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device (cpu/cuda)")
    args = parser.parse_args()

    device = torch.device(args.device)

    # --- Load code ---
    config = QuantumCodeRegistry.get_code(args.code)
    x_stabs, _ = split_css_stabilizers(config["stabs"])
    all_qubits = set()
    for s in x_stabs:
        for p in s.split("*"):
            all_qubits.add(int(p.strip()[1:]))
    n_qubits = max(all_qubits) + 1

    if args.topology:
        topo, topo_name = parse_topology_spec(args.topology, n_qubits)
    else:
        topo, topo_name = get_topology(args.code, n_qubits)

    init = np.zeros((len(x_stabs), n_qubits), dtype=int)
    for i, s in enumerate(x_stabs):
        for p in s.split("*"):
            init[i, int(p.strip()[1:])] = 1

    print(f"Code: {args.code}")
    print(f"  Qubits: {n_qubits}, X-stabs: {len(x_stabs)}, Topology: {topo_name}")

    pair_costs, _ = precompute_pair_costs(topo, n_qubits)

    # --- Determine input dimension ---
    dummy_feats = extract_pivot_features(init, 0, 0)
    input_dim = len(dummy_feats)
    print(f"  Feature dimension: {input_dim}")

    safe_name = args.code.replace("/", "_")
    data_path = f"training_data/rank_{safe_name}.json"
    model_path = f"checkpoints/{safe_name}_ranker.pt"

    if args.stage in ("data", "all"):
        data = generate_rank_data(
            init, pair_costs,
            n_trajectories=args.trajectories,
            n_rollouts_per_pivot=args.rollouts,
            code_name=args.code,
        )

        os.makedirs("training_data", exist_ok=True)
        serializable = [(list(float(v) for v in d[0]), float(d[1])) for d in data]
        with open(data_path, "w") as f:
            json.dump(serializable, f)
        print(f"  Saved {len(data)} samples to {data_path}")

    if args.stage in ("train", "all"):
        if args.stage == "train":
            with open(data_path) as f:
                loaded = json.load(f)
                data = [(np.array(d[0], dtype=np.float32), d[1]) for d in loaded]
            print(f"  Loaded {len(data)} samples from {data_path}")

        model, x_mean, x_std = train_ranker(
            data, input_dim, epochs=args.epochs, device=device)

        os.makedirs("checkpoints", exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "x_mean": x_mean,
            "x_std": x_std,
            "input_dim": input_dim,
        }, model_path)
        print(f"  Saved model to {model_path}")

    if args.stage in ("eval", "all"):
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        model = TieRanker(ckpt["input_dim"]).to(device)
        model.load_state_dict(ckpt["model"])
        x_mean = ckpt["x_mean"]
        x_std = ckpt["x_std"]

        top1, top3 = evaluate_ranking(
            model, init, pair_costs,
            n_trajectories=min(100, args.trajectories // 10),
            n_rollouts=args.rollouts,
            x_mean=x_mean, x_std=x_std, device=device,
        )

    if args.stage in ("beam", "all"):
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        model = TieRanker(ckpt["input_dim"]).to(device)
        model.load_state_dict(ckpt["model"])
        x_mean = ckpt["x_mean"]
        x_std = ckpt["x_std"]

        if args.stage == "beam" or (args.stage == "all" and 'top1' in dir() and top1 > 40):
            print(f"\nBeam Search — Ranker (width={args.beam}) ...")
            best = beam_search_solve(
                init, pair_costs, model, x_mean, x_std,
                beam_width=args.beam, device=device)
            print(f"  Ranker Beam best: {best} gates")
        elif args.stage == "all":
            print(f"\nSkipping Beam Search: Top-1 accuracy {top1:.1f}% below threshold (40%)")

    if args.stage == "beam-random":
        print(f"\nBeam Search — RANDOM (width={args.beam}, no model) ...")
        best = beam_search_random(init, pair_costs, beam_width=args.beam)
        print(f"  Random Beam best: {best} gates")

    if args.stage == "beam-fillin":
        print(f"\nBeam Search — fillin_est (width={args.beam}) ...")
        best = beam_search_fillin(init, pair_costs, beam_width=args.beam)
        print(f"  Fill-in Beam best: {best} gates")


if __name__ == "__main__":
    main()
