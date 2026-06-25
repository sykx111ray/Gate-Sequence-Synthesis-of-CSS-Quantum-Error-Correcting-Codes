"""
Value Network for Steane [[7,1,3]] code MCTS evaluation.

Architecture: lightweight MLP that predicts the cost-to-go from a matrix state.
Supports two input modes:
  - raw: 21-dim flattened binary matrix (3×7)
  - extended: 21-dim + statistical features (rank, weights, etc.)

Designed for fast inference (<0.5ms GPU) during MCTS tree search.
"""

import numpy as np
import torch
import torch.nn as nn


class SteaneValueNet(nn.Module):
    """Value Network for 7-qubit Steane code (3×7 binary state → cost scalar).

    Args:
        input_dim: Input dimension (21 for raw, 26+ for extended features).
        hidden_dims: List of hidden layer dimensions.
        dropout: Dropout rate (disabled during inference).
    """

    def __init__(self, input_dim=21, hidden_dims=None, dropout=0.1):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """Forward pass. Input shape: (batch, input_dim). Output: (batch, 1)."""
        return self.net(x)

    def predict(self, x, device=None):
        """Single-sample inference, returns scalar float.
        Args:
            x: numpy array or torch tensor of shape (input_dim,).
        """
        was_training = self.training
        self.eval()
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x).float()
            if device is not None:
                x = x.to(device)
            if x.dim() == 1:
                x = x.unsqueeze(0)
            output = self.forward(x).squeeze().item()
        if was_training:
            self.train()
        return output


def matrix_to_input(matrix_state, include_features=True, feature_dict=None):
    """Convert a binary matrix state to a flattened input vector.

    Args:
        matrix_state: (M, N) binary numpy array.
        include_features: If True, append statistical features.
        feature_dict: Optional dict with pre-computed features (avoids recompute).

    Returns:
        1D numpy float32 array.
    """
    raw = matrix_state.astype(np.float32).flatten()

    if not include_features:
        return raw

    if feature_dict is not None:
        feats = feature_dict
    else:
        rank = gf2_rank_np(matrix_state)
        row_weights = matrix_state.sum(axis=1).astype(np.float32)
        col_weights = matrix_state.sum(axis=0).astype(np.float32)
        active_qubits = float(np.sum(np.any(matrix_state, axis=0)))
        feats = {
            "rank": float(rank),
            "row_weight_mean": float(np.mean(row_weights)),
            "row_weight_std": float(np.std(row_weights)),
            "col_weight_mean": float(np.mean(col_weights)),
            "col_weight_std": float(np.std(col_weights)),
            "active_qubits": active_qubits,
        }

    extra = np.array([
        feats.get("rank", 0),
        feats.get("row_weight_mean", 0),
        feats.get("row_weight_std", 0),
        feats.get("col_weight_mean", 0),
        feats.get("col_weight_std", 0),
        feats.get("active_qubits", 0),
    ], dtype=np.float32)

    return np.concatenate([raw, extra])


def gf2_rank_np(matrix):
    """Compute GF(2) rank of a binary matrix using Gaussian elimination."""
    m = matrix.copy().astype(np.uint8)
    nrows, ncols = m.shape
    rank = 0
    for col in range(ncols):
        pivot = None
        for row in range(rank, nrows):
            if m[row, col] == 1:
                pivot = row
                break
        if pivot is None:
            continue
        if pivot != rank:
            m[[rank, pivot]] = m[[pivot, rank]]
        for row in range(nrows):
            if row != rank and m[row, col] == 1:
                m[row] ^= m[rank]
        rank += 1
        if rank == nrows:
            break
    return rank


class CostNormalizer:
    """Normalize cost values for stable training.

    Stores normalization parameters and provides forward/backward transforms.
    """

    def __init__(self):
        self.mean = 0.0
        self.std = 1.0

    def fit(self, cost_array):
        """Compute mean/std from cost data."""
        self.mean = float(np.mean(cost_array))
        self.std = float(np.std(cost_array))
        if self.std < 1e-8:
            self.std = 1.0

    def normalize(self, cost):
        """Transform cost → normalized value."""
        return (cost - self.mean) / self.std

    def denormalize(self, norm_value):
        """Transform normalized value → cost."""
        return norm_value * self.std + self.mean

    def state_dict(self):
        return {"mean": self.mean, "std": self.std}

    def load_state_dict(self, d):
        self.mean = d["mean"]
        self.std = d["std"]
