import itertools
import numpy as np
import torch
import sys
from pathlib import Path
import os, argparse
import time, datetime as dt
import torch.nn.functional as F
import matplotlib.pyplot as plt

def simulate_linear_to_origin_trajectories(N=10, radius=2.0, seed=1):
    x_funcs, y_funcs = [None]*(N+1), [None]*(N+1)   # 1-indexed to mirror R
    x_funcs[1] = lambda t: np.zeros_like(t)
    y_funcs[1] = lambda t: np.zeros_like(t)
    for i in range(2, N+1):
        theta = 2*np.pi*(i-2)/(N-1)
        x0, y0 = radius*np.cos(theta), radius*np.sin(theta)
        x_funcs[i] = (lambda x0: (lambda t: (1.0 - t)*x0))(x0)
        y_funcs[i] = (lambda y0: (lambda t: (1.0 - t)*y0))(y0)
    return x_funcs, y_funcs

def simulate_single_cluster_anchored_drift(
    N: int = 200,
    init_spread: float = 2.0,   # Standard deviation of initial positions
    drift_scale: float = 0.5,   # Scale of smooth random wandering for free nodes
    num_bases: int = 3,         # Number of Fourier components
    seed: int | None = None,
):
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    x_funcs = [None] * (N + 1)
    y_funcs = [None] * (N + 1)

    # --- Node 1: Fixed at Origin (0, 0) [Fixes Translation] ---
    x_funcs[1] = lambda t: np.zeros_like(np.asarray(t, dtype=float))
    y_funcs[1] = lambda t: np.zeros_like(np.asarray(t, dtype=float))

    # --- Node 2: Constrained to Positive x-axis (Straight Line) [Fixes Rotation] ---
    x0_node2 = float(np.abs(rng.normal(2.0, 0.5)) + 1.0) # Start > 0
    x1_node2 = float(x0_node2 + rng.normal(0, drift_scale)) # Linear endpoint > 0
    
    x_funcs[2] = lambda t, x0=x0_node2, x1=x1_node2: (1.0 - np.asarray(t, dtype=float)) * x0 + np.asarray(t, dtype=float) * x1
    y_funcs[2] = lambda t: np.zeros_like(np.asarray(t, dtype=float))

    # --- Helper Generator for Nodes 3..N ---
    def generate_random_path_2d(x0, y0):
        ax = rng.normal(0, drift_scale, size=num_bases)
        bx = rng.normal(0, drift_scale, size=num_bases)
        ay = rng.normal(0, drift_scale, size=num_bases)
        by = rng.normal(0, drift_scale, size=num_bases)

        def fx(t):
            t_arr = np.asarray(t, dtype=float)
            drift = np.zeros_like(t_arr)
            for m in range(1, num_bases + 1):
                drift += ax[m - 1] * np.sin(m * np.pi * t_arr) + bx[m - 1] * (1.0 - np.cos(m * np.pi * t_arr))
            return x0 + drift

        def fy(t):
            t_arr = np.asarray(t, dtype=float)
            drift = np.zeros_like(t_arr)
            for m in range(1, num_bases + 1):
                drift += ay[m - 1] * np.sin(m * np.pi * t_arr) + by[m - 1] * (1.0 - np.cos(m * np.pi * t_arr))
            return y0 + drift

        return fx, fy

    # --- Nodes 3 to N: Free 2D Random Drift ---
    for idx in range(3, N + 1):
        x0 = rng.normal(0, init_spread)
        y0 = rng.normal(0, init_spread)
        x_funcs[idx], y_funcs[idx] = generate_random_path_2d(x0, y0)

    return x_funcs, y_funcs

def simulate_single_cluster_random_drift(
    N: int = 200,
    init_spread: float = 2.0,   # Standard deviation of initial positions around origin
    drift_scale: float = 0.5,   # Scale of smooth random wandering
    num_bases: int = 3,         # Number of Fourier components (higher = curvier paths)
    seed: int | None = None,
):
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    x_funcs = [None] * (N + 1)
    y_funcs = [None] * (N + 1)

    # Node 1: Anchored statically at origin (0, 0)
    x_funcs[1] = lambda t: np.zeros_like(np.asarray(t, dtype=float))
    y_funcs[1] = lambda t: np.zeros_like(np.asarray(t, dtype=float))

    def generate_random_path(x0, y0):
        # Sample random coefficients for x and y motions
        ax = rng.normal(0, drift_scale, size=num_bases)
        bx = rng.normal(0, drift_scale, size=num_bases)
        ay = rng.normal(0, drift_scale, size=num_bases)
        by = rng.normal(0, drift_scale, size=num_bases)

        def fx(t):
            t_arr = np.asarray(t, dtype=float)
            drift = np.zeros_like(t_arr)
            for m in range(1, num_bases + 1):
                drift += ax[m - 1] * np.sin(m * np.pi * t_arr) + bx[m - 1] * (1.0 - np.cos(m * np.pi * t_arr))
            return x0 + drift

        def fy(t):
            t_arr = np.asarray(t, dtype=float)
            drift = np.zeros_like(t_arr)
            for m in range(1, num_bases + 1):
                drift += ay[m - 1] * np.sin(m * np.pi * t_arr) + by[m - 1] * (1.0 - np.cos(m * np.pi * t_arr))
            return y0 + drift

        return fx, fy

    # Nodes 2 to N: Distributed around origin and wandering smoothly
    for idx in range(2, N + 1):
        x0 = rng.normal(0, init_spread)
        y0 = rng.normal(0, init_spread)
        x_funcs[idx], y_funcs[idx] = generate_random_path(x0, y0)

    return x_funcs, y_funcs

def simulate_two_group_linear_to_centers(
    N: int = 10,
    radius: float = 2.0,
    center_A=(0.0, 0.0),
    center_B=(4.0, 0.0),
    seed: int | None = None,
):
    if seed is not None:
        np.random.seed(seed)

    n1 = (N + 1) // 2
    n2 = N - n1

    cxA, cyA = center_A
    cxB, cyB = center_B

    x_funcs = [None] * (N + 1)
    y_funcs = [None] * (N + 1)

    def lin_to_center(x0, y0, cx, cy):
        return (lambda t: (1.0 - t) * x0 + t * cx), (lambda t: (1.0 - t) * y0 + t * cy)

    x_funcs[1] = lambda t, cx=cxA: np.full_like(t, cx, dtype=float)
    y_funcs[1] = lambda t, cy=cyA: np.full_like(t, cy, dtype=float)

    kA = max(1, n1 - 1)
    for idx in range(2, n1 + 1):
        k = idx - 2
        theta = 2.0 * np.pi * (k / kA)
        x0 = cxA + radius * np.cos(theta)
        y0 = cyA + radius * np.sin(theta)
        fx, fy = lin_to_center(x0, y0, cxA, cyA)
        x_funcs[idx], y_funcs[idx] = fx, fy

    if n2 > 0:
        firstB = n1 + 1
        x_funcs[firstB] = lambda t, cx=cxB: np.full_like(t, cx, dtype=float)
        y_funcs[firstB] = lambda t, cy=cyB: np.full_like(t, cy, dtype=float)

        kB = max(1, n2 - 1)
        for offs, idx in enumerate(range(firstB + 1, N + 1)):
            theta = 2.0 * np.pi * (offs / kB)
            x0 = cxB + radius * np.cos(theta)
            y0 = cyB + radius * np.sin(theta)
            fx, fy = lin_to_center(x0, y0, cxB, cyB)
            x_funcs[idx], y_funcs[idx] = fx, fy

    return x_funcs, y_funcs


def simulate_events_thinning(
    N,
    beta,
    x_funcs,
    y_funcs,
    T=1.0,
    seed=1,
    plot_heatmap=False,
    save_heatmap=False,
    out_dir=None,
):
    rng = np.random.default_rng(seed)

    beta = np.asarray(beta)

    if beta.ndim == 0:
        # Scalar beta
        max_lam = np.exp(beta)
        beta_scalar = True
    else:
        if beta.shape != (N,):
            raise ValueError(f"beta must be a scalar or have shape ({N},)")
        max_lam = np.exp(2 * np.max(beta))
        beta_scalar = False

    senders, receivers, times = [], [], []

    for i in range(N):
        for j in range(N):
            if i == j:
                continue

            t = 0.0
            while t < T:
                t += -np.log(rng.uniform()) / max_lam
                if t >= T:
                    break

                dx = x_funcs[i + 1](t) - x_funcs[j + 1](t)
                dy = y_funcs[i + 1](t) - y_funcs[j + 1](t)

                if beta_scalar:
                    lam = np.exp(beta - (dx * dx + dy * dy))
                else:
                    lam = np.exp(beta[i] + beta[j] - (dx * dx + dy * dy))

                if rng.uniform() <= lam / max_lam:
                    senders.append(i)
                    receivers.append(j)
                    times.append(t)

    senders = np.asarray(senders, dtype=np.int64)
    receivers = np.asarray(receivers, dtype=np.int64)
    times = np.asarray(times, dtype=np.float64)

    if plot_heatmap:
        counts = np.zeros((N, N), dtype=int)
        np.add.at(counts, (senders, receivers), 1)

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(counts, origin="lower", cmap="viridis")

        ax.set_xlabel("Receiver")
        ax.set_ylabel("Sender")
        ax.set_title("Total Connections")

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Number of events")

        plt.tight_layout()

        if save_heatmap:
            fig.savefig(out_dir / "data_heatmap.png",
                        dpi=300, bbox_inches='tight')

        plt.show()

    return senders, receivers, times
    
def build_pairs_and_event_tensors(N, senders, receivers, times, device="cpu", dtype=torch.float64):
    """
    Build:
      - pairs: undirected (i<j) list [P,2] using 0-based node ids
      - event_pair: for each directed event, the index of its undirected pair
      - event_t: event times in [0,1]
    """
    senders  = np.asarray(senders)
    receivers= np.asarray(receivers)

    if senders.min() == 1 and receivers.min() == 1:
        senders0   = senders - 1
        receivers0 = receivers - 1
    else:
        senders0, receivers0 = senders, receivers

    pairs = all_undirected_pairs(N, device=device)
    p_np  = pairs.detach().cpu().numpy()
    pair_map = {(int(a), int(b)): idx for idx, (a, b) in enumerate(p_np)}

    E = len(times)
    event_t = torch.tensor(times, device=device, dtype=dtype)
    event_pair_idx = torch.empty(E, device=device, dtype=torch.long)

    for e in range(E):
        i = int(senders0[e]); j = int(receivers0[e])
        if i == j:
            raise ValueError(f"Self-loop event at node {i} (0-based). No (i,i) pair exists.")
        a, b = (i, j) if i < j else (j, i)
        try:
            event_pair_idx[e] = pair_map[(a, b)]
        except KeyError:
            raise KeyError(f"Event ({i},{j}) (0-based) not in undirected pairs. "
                           f"Check indexing/base or N. max id seen={max(senders0.max(), receivers0.max())}, N={N}")

    return pairs, event_t, event_pair_idx

# =====================
# Pairs and β helpers
# =====================
def all_undirected_pairs(N: int, device=None) -> torch.Tensor:
    nodes = torch.arange(N, device=device)
    return torch.combinations(nodes, r=2)