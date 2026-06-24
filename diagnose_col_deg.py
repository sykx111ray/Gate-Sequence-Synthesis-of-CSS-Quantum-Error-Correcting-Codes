"""
列度均质性诊断：验证"列度 CV → MinDeg 改善"假说。

对全部 10 个 CSS 码，测量初始 X-stabilizer 矩阵的列度分布，
与瓶颈分析数据中的 MinDeg 改善做相关性检验。

用法：python -u diagnose_col_deg.py
"""

import json
import numpy as np

from quantum_registry import QuantumCodeRegistry
from quantum_mcts import split_css_stabilizers


# MinDeg improvement from bottleneck data (Random - MinDeg) / Random * 100
# Positive = MinDeg better, negative = MinDeg worse
MINDEG_IMPROVEMENT = {
    "7_1_3_Steane_Code": (10.4 - 9.0) / 10.4 * 100,         # +13.5%
    "9_1_3_Rotated_Surface_Logical_0": (43.8 - 20.0) / 43.8 * 100,  # +54.3%
    "15_1_3_Reed_Muller_Code": (31.2 - 28.0) / 31.2 * 100,   # +10.3%
    "15_7_3_Hamming_Code": (31.2 - 28.0) / 31.2 * 100,       # +10.3%
    "25_1_5_Rotated_Surface_Logical_0": (334.2 - 102.2) / 334.2 * 100,  # +69.4%
    "72_12_6_BB_Code": (7457.5 - 7274.9) / 7457.5 * 100,     # +2.4%
    "90_10_10_BB_Code": (6694.0 - 4151.5) / 6694.0 * 100,    # +38.0%
    "108_12_6_BB_Code": (21611.4 - 18332.3) / 21611.4 * 100, # +15.2%
    "144_12_12_Gross_Code": (39441.4 - 29974.8) / 39441.4 * 100,  # +24.0%
    "288_12_12_BB_Code": (168353.1 - 193965.4) / 168353.1 * 100,  # -15.2%
}

# BB code polynomial parameters from quantum_registry.py
BB_POLY_PARAMS = {
    "72_12_6_BB_Code":    {"l": 6,  "m": 6,  "a": ([3], [1,2]),    "b": ([1,2], [3])},
    "90_10_10_BB_Code":   {"l": 3,  "m": 15, "a": ([9], [1,2]),    "b": ([2,7], [0])},
    "108_12_6_BB_Code":   {"l": 6,  "m": 9,  "a": ([3], [1,2]),    "b": ([1,2], [3])},
    "144_12_12_Gross_Code": {"l": 6, "m": 12, "a": ([3], [1,2]),   "b": ([1,2], [3])},
    "288_12_12_BB_Code":  {"l": 12, "m": 12, "a": ([3], [2,7]),    "b": ([1,2], [3])},
}


def compute_col_deg_stats(code_name):
    """Load code, build initial X-stabilizer matrix, compute column degree stats."""
    config = QuantumCodeRegistry.get_code(code_name)
    x_stabs, _ = split_css_stabilizers(config["stabs"])

    all_qubits = set()
    for s in x_stabs:
        for p in s.split("*"):
            all_qubits.add(int(p.strip()[1:]))
    n_qubits = max(all_qubits) + 1

    init = np.zeros((len(x_stabs), n_qubits), dtype=int)
    for i, s in enumerate(x_stabs):
        for p in s.split("*"):
            init[i, int(p.strip()[1:])] = 1

    # Column degrees = sum of each column
    col_degrees = init.sum(axis=0).astype(int)

    mean_deg = float(np.mean(col_degrees))
    std_deg = float(np.std(col_degrees))
    cv = std_deg / max(mean_deg, 0.001)  # coefficient of variation

    # How many columns have the modal degree
    mode_count = int(np.max(np.bincount(col_degrees)))
    mode_pct = mode_count / n_qubits * 100

    # Entropy of degree distribution (normalized)
    bins = np.bincount(col_degrees)
    bins = bins[bins > 0]
    probs = bins / bins.sum()
    entropy = -np.sum(probs * np.log(probs))
    max_entropy = np.log(len(bins)) if len(bins) > 1 else 1.0
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0

    # Distinct degree values
    n_distinct = len(bins)

    return {
        "code": code_name,
        "n_qubits": n_qubits,
        "n_x_stabs": len(x_stabs),
        "col_deg_mean": round(mean_deg, 2),
        "col_deg_std": round(std_deg, 2),
        "col_deg_cv": round(cv, 4),
        "col_deg_min": int(np.min(col_degrees)),
        "col_deg_max": int(np.max(col_degrees)),
        "col_deg_mode_pct": round(mode_pct, 1),
        "col_deg_n_distinct": n_distinct,
        "col_deg_norm_entropy": round(norm_entropy, 3),
    }


def main():
    all_codes = list(MINDEG_IMPROVEMENT.keys())

    print("=" * 95)
    print("COLUMN DEGREE DISTRIBUTION vs MinDeg IMPROVEMENT")
    print("=" * 95)

    results = {}
    for code_name in all_codes:
        r = compute_col_deg_stats(code_name)
        r["mindeg_improvement_pct"] = round(MINDEG_IMPROVEMENT[code_name], 1)
        results[code_name] = r

    # Print table
    print(f"\n{'Code':<35} {'DegMean':>7} {'DegStd':>7} {'CV':>7} "
          f"{'Mode%':>6} {'Distinct':>8} {'Entropy':>7} {'MinDeg+%':>8}")
    print("-" * 95)

    for code_name in all_codes:
        r = results[code_name]
        cv_flag = " ***" if r["col_deg_cv"] < 0.1 else ""
        print(f"  {code_name:<33} {r['col_deg_mean']:>7.2f} {r['col_deg_std']:>7.2f} "
              f"{r['col_deg_cv']:>7.4f} {r['col_deg_mode_pct']:>5.1f}% "
              f"{r['col_deg_n_distinct']:>8} {r['col_deg_norm_entropy']:>7.3f} "
              f"{r['mindeg_improvement_pct']:>+7.1f}%{cv_flag}")

    print("-" * 95)
    print("  *** = CV < 0.1 (highly homogeneous column degrees)")

    # Correlation
    cvs = np.array([results[c]["col_deg_cv"] for c in all_codes], dtype=float)
    imps = np.array([results[c]["mindeg_improvement_pct"] for c in all_codes], dtype=float)
    entropies = np.array([results[c]["col_deg_norm_entropy"] for c in all_codes], dtype=float)

    r_cv = np.corrcoef(cvs, imps)[0, 1]
    r_ent = np.corrcoef(entropies, imps)[0, 1]

    print(f"\nPearson correlation:")
    print(f"  col_deg_CV     vs MinDeg_improvement: r = {r_cv:+.3f}")
    print(f"  col_deg_entropy vs MinDeg_improvement: r = {r_ent:+.3f}")

    if abs(r_cv) > 0.7:
        print(f"\n  >>> Hypothesis SUPPORTED: CV strongly correlates with MinDeg improvement <<<")
    elif abs(r_cv) > 0.3:
        print(f"\n  >>> Moderate correlation. Other factors (torus shape, polynomial params) also matter <<<")
    else:
        print(f"\n  >>> Weak correlation. Column degree homogeneity alone does NOT explain MinDeg variation <<<")

    # BB code specific analysis
    print(f"\n{'='*95}")
    print(f"BB CODE POLYNOMIAL PARAMETER ANALYSIS")
    print(f"{'='*95}")
    print(f"\n{'Code':<25} {'(l,m)':>8} {'a_terms':>22} {'b_terms':>22} "
          f"{'CV':>7} {'MinDeg+%':>8}")
    print("-" * 95)

    for code_name in all_codes:
        if "_BB_Code" not in code_name and "_Gross_Code" not in code_name:
            continue
        r = results[code_name]
        pp = BB_POLY_PARAMS.get(code_name, {})
        a_str = f"x^{pp['a'][0]} y^{pp['a'][1]}" if pp else "N/A"
        b_str = f"x^{pp['b'][0]} y^{pp['b'][1]}" if pp else "N/A"
        lm = f"({pp.get('l','?')},{pp.get('m','?')})" if pp else "N/A"
        print(f"  {code_name:<23} {lm:>8} {a_str:>22} {b_str:>22} "
              f"{r['col_deg_cv']:>7.4f} {r['mindeg_improvement_pct']:>+7.1f}%")

    print("-" * 95)

    # Polynomial grouping insight
    print(f"\nPolynomial family grouping:")
    fam_a = [c for c in all_codes if "_BB_Code" in c or "_Gross_Code" in c]
    for code in fam_a:
        pp = BB_POLY_PARAMS.get(code, {})
        a_key = str(pp.get('a', 'N/A'))
        b_key = str(pp.get('b', 'N/A'))
        r = results[code]
        print(f"  {code:<30} poly(a={a_key}, b={b_key})  CV={r['col_deg_cv']:.4f}  "
              f"MinDeg={r['mindeg_improvement_pct']:+.1f}%")


if __name__ == "__main__":
    main()
