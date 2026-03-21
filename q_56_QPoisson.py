"""
QPoisson - Quantum Poisson Regression
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.utils import algorithm_globals

SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

CSV_DRAWN = "/Users/4c/Desktop/GHQ/data/loto7hh_4582_k22.csv"
CSV_ALL   = "/Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv"

MIN_VAL = [1, 2, 3, 4, 5, 6, 7]
MAX_VAL = [33, 34, 35, 36, 37, 38, 39]
NUM_QUBITS = 5
LAMBDA_REG = 0.01
IRLS_ITER = 25
EPS = 1e-8


def load_draws():
    df = pd.read_csv(CSV_DRAWN)
    return df.values


def build_empirical(draws, pos):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    for row in draws:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    return freq / freq.sum()


def value_to_features(v):
    theta = v * np.pi / 31.0
    return np.array([theta * (k + 1) for k in range(NUM_QUBITS)])


def compute_quantum_kernel():
    n_states = 1 << NUM_QUBITS
    fmap = ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=1)

    statevectors = []
    for v in range(n_states):
        feat = value_to_features(v)
        circ = fmap.assign_parameters(feat)
        sv = Statevector.from_instruction(circ)
        statevectors.append(sv)

    K = np.zeros((n_states, n_states))
    for i in range(n_states):
        for j in range(i, n_states):
            fid = abs(statevectors[i].inner(statevectors[j])) ** 2
            K[i, j] = fid
            K[j, i] = fid

    return K


def quantum_poisson_regression(K, y, lam=LAMBDA_REG, max_iter=IRLS_ITER):
    n = K.shape[0]
    y_safe = np.maximum(y, EPS)
    eta = np.log(y_safe + EPS)

    for _ in range(max_iter):
        mu = np.exp(np.clip(eta, -20, 20))
        mu = np.maximum(mu, EPS)
        z = eta + (y_safe - mu) / mu
        W = np.diag(mu)
        alpha = np.linalg.solve(
            K.T @ W @ K + lam * np.eye(n), K.T @ W @ z)
        eta_new = K @ alpha
        if np.max(np.abs(eta_new - eta)) < 1e-8:
            break
        eta = eta_new

    pred = np.exp(np.clip(eta, -20, 20))
    pred = np.maximum(pred, 0)
    if pred.sum() > 0:
        pred /= pred.sum()
    return pred


def greedy_combo(dists):
    combo = []
    used = set()
    for pos in range(7):
        ranked = sorted(enumerate(dists[pos]),
                        key=lambda x: x[1], reverse=True)
        for mv, score in ranked:
            actual = int(mv) + MIN_VAL[pos]
            if actual > MAX_VAL[pos]:
                continue
            if actual in used:
                continue
            if combo and actual <= combo[-1]:
                continue
            combo.append(actual)
            used.add(actual)
            break
    return combo


def main():
    draws = load_draws()
    print(f"Ucitano izvucenih kombinacija: {len(draws)}")

    df_all_head = pd.read_csv(CSV_ALL, nrows=3)
    print(f"Graf svih kombinacija: {CSV_ALL}")
    print(f"  Primer: {df_all_head.values[0].tolist()} ... "
          f"{df_all_head.values[-1].tolist()}")

    print(f"\n--- Kvantni kernel (ZZFeatureMap, {NUM_QUBITS}q, reps=1) ---")
    K = compute_quantum_kernel()
    print(f"  Kernel matrica: {K.shape}, rang: {np.linalg.matrix_rank(K)}")

    print(f"\n--- QPoisson: log link, IRLS ({IRLS_ITER} iter) ---")
    dists = []
    for pos in range(7):
        y = build_empirical(draws, pos)
        pred = quantum_poisson_regression(K, y)

        dists.append(pred)

        mse = np.mean((pred - y) ** 2)
        top_idx = np.argsort(pred)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{pred[i]:.3f}" for i in top_idx)
        print(f"  Poz {pos+1}: MSE={mse:.6f}  {info}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QPoisson, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()



"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- Kvantni kernel (ZZFeatureMap, 5q, reps=1) ---
  Kernel matrica: (32, 32), rang: 32

--- QPoisson: log link, IRLS (25 iter) ---
  Poz 1: MSE=0.000259  1:0.120 | 2:0.117 | 3:0.091
  Poz 2: MSE=0.000137  8:0.070 | 5:0.064 | 9:0.060
  Poz 3: MSE=0.000091  13:0.053 | 15:0.052 | 12:0.051
  Poz 4: MSE=0.000065  23:0.052 | 18:0.051 | 19:0.050
  Poz 5: MSE=0.000074  26:0.058 | 27:0.053 | 25:0.053
  Poz 6: MSE=0.000112  32:0.074 | 33:0.068 | 35:0.067
  Poz 7: MSE=0.000269  7:0.128 | 38:0.120 | 37:0.100

==================================================
Predikcija (QPoisson, deterministicki, seed=39):
[1, 8, 13, 23, 26, 32, 38]
==================================================
"""



"""
QPoisson - Quantum Poisson Regression

Isti kvantni kernel (ZZFeatureMap, 5 qubita)
Log link: μ = exp(η), η = K @ α
IRLS (25 iteracija): Poisson težine W = diag(μ), radna zavisna z = η + (y − μ)/μ
Pogodan za frekvencije / brojeve pojava
Deterministički, brz
"""
