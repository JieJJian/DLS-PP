# -*- coding: utf-8 -*-
"""
Dynamic Latent Space Models for Point-Process Networks via Regularized B-Splines
Core Mathematics, Profile Likelihood, Optimization Engines, and GGN-BIC Evaluation.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional, Union, Dict, List
import scipy.interpolate as interp
import matplotlib.pyplot as plt
from pathlib import Path
import torch.nn.functional as F

import itertools
import math
import random

# ==========================================
# 1. MATHEMATICAL HELPERS & SPLINE BUILDERS
# ==========================================

def leggauss_quadrature(n: int, T: float, device: torch.device, dtype=torch.float64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generates Gauss-Legendre quadrature nodes and weights scaled to [0, T]."""
    u, w = np.polynomial.legendre.leggauss(n)
    nodes = torch.tensor(0.5 * (u + 1.0) * T, device=device, dtype=dtype)
    weights = torch.tensor(0.5 * w * T, device=device, dtype=dtype)
    return nodes, weights

def evaluate_bspline_basis_and_derivatives(t: torch.Tensor, K: int, T: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluates uniform clamped cubic B-spline basis functions and derivatives."""
    t_np = t.detach().cpu().numpy()
    knots = np.concatenate(([0.0]*3, np.linspace(0.0, T, K - 2), [T]*3))
    
    Phi = np.zeros((len(t_np), K))
    dPhi = np.zeros((len(t_np), K))
    d2Phi = np.zeros((len(t_np), K))
    
    for k in range(K):
        c = np.zeros(K)
        c[k] = 1.0
        spline = interp.BSpline(knots, c, 3)
        Phi[:, k] = spline(t_np)
        dPhi[:, k] = spline(t_np, nu=1)
        d2Phi[:, k] = spline(t_np, nu=2)
        
    return (torch.tensor(Phi, device=t.device, dtype=t.dtype),
            torch.tensor(dPhi, device=t.device, dtype=t.dtype),
            torch.tensor(d2Phi, device=t.device, dtype=t.dtype))

def compute_penalty_gram_matrices(K: int, T: float, n_quad: int = 200, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calculates the first and second-derivative penalty Gram matrices."""
    nodes, weights = leggauss_quadrature(n_quad, T, device=device or torch.device('cpu'))
    _, dPhi, d2Phi = evaluate_bspline_basis_and_derivatives(nodes, K, T)
    
    R = torch.mm(dPhi.t(), dPhi * weights.unsqueeze(1))
    S = torch.mm(d2Phi.t(), d2Phi * weights.unsqueeze(1))
    return R, S

# ==========================================
# 2. CORE OPTIMIZATION MODEL CLASS
# ==========================================

class DynamicLSM(nn.Module):
    def __init__(self, N: int, K: int, model_type: str = 'model1', device: str = 'cpu'):
        super().__init__()
        self.N = N
        self.K = K
        self.model_type = model_type
        self.device = torch.device(device)
        
        self.Cx = nn.Parameter(torch.randn(N, K, device=self.device, dtype=torch.float64) * 0.1)
        self.Cy = nn.Parameter(torch.randn(N, K, device=self.device, dtype=torch.float64) * 0.1)
        
        if model_type in ['model1', 'model3']:
            self.beta = nn.Parameter(torch.zeros(N, device=self.device, dtype=torch.float64))
        else:
            self.beta = nn.Parameter(torch.zeros(1, device=self.device, dtype=torch.float64))

    def apply_anchoring_constraints(self):
        """Enforces geometric identifiability invariants."""
        if self.model_type == 'model3':
            return
        with torch.no_grad():
            self.Cx[0, :] = 0.0
            self.Cy[0, :] = 0.0
            self.Cy[1, :] = 0.0

    def forward_lambda_quadrature(self, phi_quad: torch.Tensor) -> torch.Tensor:
        """Calculates pairwise spatial cross-distance trajectories across GLQ nodes."""
        X = torch.mm(self.Cx, phi_quad.t())
        Y = torch.mm(self.Cy, phi_quad.t())
        dist_sq = (X.unsqueeze(1) - X.unsqueeze(0))**2 + (Y.unsqueeze(1) - Y.unsqueeze(0))**2
        
        if self.model_type == 'model1':
            beta_mat = self.beta.unsqueeze(1) + self.beta.unsqueeze(0)
            return torch.exp(beta_mat.unsqueeze(2) - dist_sq)
        elif self.model_type == 'model2':
            return torch.exp(self.beta - dist_sq)
        else:
            beta_mat = self.beta.unsqueeze(1) + self.beta.unsqueeze(0)
            return torch.exp(beta_mat).unsqueeze(2).expand(-1, -1, phi_quad.shape[0])

    def compute_log_likelihood(self, events_data: Dict, phi_events: torch.Tensor, phi_quad: torch.Tensor, w_quad: torch.Tensor) -> torch.Tensor:
        """Computes continuous network log-likelihood using data event frames."""
        self.apply_anchoring_constraints()
        
        if self.model_type != 'model3':
            X_ev = torch.mm(self.Cx, phi_events.t())
            Y_ev = torch.mm(self.Cy, phi_events.t())
            s = events_data['senders']
            r = events_data['receivers']
            idx = events_data['event_indices']
            
            dist_ev = (X_ev[s, idx] - X_ev[r, idx])**2 + (Y_ev[s, idx] - Y_ev[r, idx])**2
            
            if self.model_type == 'model1':
                log_lambdas = self.beta[s] + self.beta[r] - dist_ev
            else:
                log_lambdas = self.beta - dist_ev
        else:
            s = events_data['senders']
            r = events_data['receivers']
            log_lambdas = self.beta[s] + self.beta[r]
            
        term_events = torch.sum(log_lambdas)
        lam_quad = self.forward_lambda_quadrature(phi_quad)
        integral_mat = torch.sum(lam_quad * w_quad, dim=2)
        mask = ~torch.eye(self.N, device=self.device, dtype=torch.bool)
        term_survival = torch.sum(integral_mat[mask])
        
        return term_events - term_survival

    def profile_update_baselines(self, events_data: Dict, phi_quad: torch.Tensor, w_quad: torch.Tensor):
        """Executes profile likelihood updates for the background intercepts."""
        with torch.no_grad():
            mask = ~torch.eye(self.N, device=self.device, dtype=torch.bool)
            s, r = events_data['senders'], events_data['receivers']
            M_total = len(s)
            M_i = torch.zeros(self.N, device=self.device, dtype=torch.float64)
            M_i.index_add_(0, s, torch.ones_like(s, dtype=torch.float64))
            M_i.index_add_(0, r, torch.ones_like(r, dtype=torch.float64))

            if self.model_type == 'model2':
                X = torch.mm(self.Cx, phi_quad.t())
                Y = torch.mm(self.Cy, phi_quad.t())
                dist_sq = (X.unsqueeze(1) - X.unsqueeze(0))**2 + (Y.unsqueeze(1) - Y.unsqueeze(0))**2
                int_decay = torch.sum(torch.exp(-dist_sq) * w_quad, dim=2)
                denom = torch.sum(int_decay[mask])
                self.beta.copy_(torch.log(torch.tensor([M_total], device=self.device) / denom))
                
            elif self.model_type == 'model1':
                X = torch.mm(self.Cx, phi_quad.t())
                Y = torch.mm(self.Cy, phi_quad.t())
                dist_sq = (X.unsqueeze(1) - X.unsqueeze(0))**2 + (Y.unsqueeze(1) - Y.unsqueeze(0))**2
                int_decay = torch.sum(torch.exp(-dist_sq) * w_quad, dim=2)
                
                beta_est = self.beta.clone()
                for _ in range(10):
                    denom = torch.sum(torch.exp(beta_est).unsqueeze(0) * int_decay, dim=1) - torch.exp(beta_est)*int_decay.diagonal()
                    beta_est = torch.log((M_i + 1e-9) / (denom + 1e-9))
                self.beta.copy_(beta_est)

# ==========================================
# 3. COMPREHENSIVE GGN & BIC COMPILER
# ==========================================
@torch.no_grad()
def conjugate_gradient_solver(A_fn, b: torch.Tensor, tol: float = 1e-5, max_iter: int = 200) -> torch.Tensor:
    """Implements a standard matrix-free linear Conjugate Gradient engine."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    r_dot_old = torch.dot(r, r)
    
    for _ in range(max_iter):
        Ap = A_fn(p)
        alpha = r_dot_old / (torch.dot(p, Ap) + 1e-12)
        x += alpha * p
        r -= alpha * Ap
        r_dot_new = torch.dot(r, r)
        if torch.sqrt(r_dot_new) < tol:
            break
        p = r + (r_dot_new / r_dot_old) * p
        r_dot_old = r_dot_new
    return x

def compute_unified_spline_bic(model: DynamicLSM, events_data: Dict, phi_events: torch.Tensor, 
                              phi_quad: torch.Tensor, w_quad: torch.Tensor, 
                              lam1: float, lam2: float, lam3: float, n_probes: int = 32) -> Tuple[float, float]:
    """Computes the unified trajectory space BIC using matrix-free GGN Hutchinson estimation."""
    N, K = model.N, model.K
    device = model.Cx.device
    R, S = compute_penalty_gram_matrices(K, torch.sum(w_quad).item(), device=device)
    
    d_splines = 2 * N * K
    P_block = 2.0 * (lam1 * R + lam2 * S + lam3 * torch.eye(K, device=device, dtype=torch.float64))
    
    def apply_penalty_hessian(v: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(v)
        Cx_v = v[0 : N*K].view(N, K)
        out[0 : N*K] = torch.mm(Cx_v, P_block).view(-1)
        Cy_v = v[N*K : 2*N*K].view(N, K)
        out[N*K : 2*N*K] = torch.mm(Cy_v, P_block).view(-1)
        return out

    def apply_lik_ggn_splines(v: torch.Tensor) -> torch.Tensor:
        X = torch.mm(model.Cx, phi_quad.t())
        Y = torch.mm(model.Cy, phi_quad.t())
        
        v_Cx = v[0 : N*K].view(N, K)
        v_Cy = v[N*K : 2*N*K].view(N, K)
        v_X = torch.mm(v_Cx, phi_quad.t())
        v_Y = torch.mm(v_Cy, phi_quad.t())
        
        lam = model.forward_lambda_quadrature(phi_quad)
        d_dist = -2.0 * ((X.unsqueeze(1) - X.unsqueeze(0))*(v_X.unsqueeze(1) - v_X.unsqueeze(0)) + 
                         (Y.unsqueeze(1) - Y.unsqueeze(0))*(v_Y.unsqueeze(1) - v_Y.unsqueeze(0)))
        
        W_J = 2.0 * lam * d_dist * w_quad
        out = torch.zeros_like(v)
        
        for i in range(N):
            factor_X = -2.0 * (X[i, :] - X)
            factor_Y = -2.0 * (Y[i, :] - Y)
            proj_X = torch.sum(W_J[i, :, :] * factor_X, dim=0)
            proj_Y = torch.sum(W_J[i, :, :] * factor_Y, dim=0)
            
            out[i*K : (i+1)*K] += torch.mv(phi_quad.t(), proj_X)
            out[N*K + i*K : N*K + (i+1)*K] += torch.mv(phi_quad.t(), proj_Y)
        return out

    # Rigid transformation anchors (Node 0 origin, Node 1 fixed on X-axis)
    free_mask = torch.ones(d_splines, dtype=torch.bool, device=device)
    free_mask[0:K] = False
    free_mask[N*K : N*K + K] = False
    free_mask[N*K + K : N*K + 2*K] = False
    free_idx = torch.where(free_mask)[0]
    d_free = len(free_idx)
    
    hutch_sum = 0.0
    for _ in range(n_probes):
        z_free = torch.empty(d_free, device=device, dtype=torch.float64).bernoulli_().mul_(2).sub_(1)
        
        def total_system_operator(v_free: torch.Tensor) -> torch.Tensor:
            v_full = torch.zeros(d_splines, device=device, dtype=torch.float64)
            v_full[free_idx] = v_free
            res_full = apply_lik_ggn_splines(v_full) + apply_penalty_hessian(v_full) + 1e-6 * v_full
            return res_full[free_idx]
            
        inv_z_free = conjugate_gradient_solver(total_system_operator, z_free, tol=1e-6, max_iter=500)
        inv_full = torch.zeros(d_splines, device=device, dtype=torch.float64)
        inv_full[free_idx] = inv_z_free
        lik_inv_full = apply_lik_ggn_splines(inv_full)
        hutch_sum += torch.dot(z_free, lik_inv_full[free_idx]).item()
        
    k_eff = max(0.0, hutch_sum / n_probes)
    log_lik = model.compute_log_likelihood(events_data, phi_events, phi_quad, w_quad).item()
    n_obs = len(events_data['senders'])
    BIC = -2.0 * log_lik + k_eff * np.log(n_obs)
    
    return BIC, k_eff, log_lik

# ==========================================
# 4. WRAPPED DRIVER TRAINING FUNCTION
# ==========================================

def fit_dynamic_lsm(model: DynamicLSM, events_data: Dict, phi_events: torch.Tensor, 
                    phi_quad: torch.Tensor, w_quad: torch.Tensor, 
                    lam1: float, lam2: float, lam3: float, 
                    epochs: int = 100, lr: float = 0.01,
                    batch_size_events: Optional[int] = None,
                    batch_size_quad: Optional[int] = None) -> float:
    """
    Runs optimization over trajectory spline parameters using either Full-Batch 
    or Minibatch Gradient Descent.
    
    If batch_size_events or batch_size_quad are specified, the training uses 
    unbiased stochastic gradient updates.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    device = model.device
    
    # Calculate penalty matrices
    R, S = compute_penalty_gram_matrices(model.K, torch.sum(w_quad).item(), device=device)
    
    num_events = len(events_data['senders'])
    num_quad = phi_quad.shape[0]
    
    # Determine if we should use minibatching
    use_minibatch = (batch_size_events is not None) or (batch_size_quad is not None)
    
    # Set default batch sizes if only one is specified
    b_events = batch_size_events if batch_size_events is not None else num_events
    b_quad = batch_size_quad if batch_size_quad is not None else num_quad
    
    # Clamp batch sizes to maximum available data sizes
    b_events = min(b_events, num_events)
    b_quad = min(b_quad, num_quad)
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        if use_minibatch:
            # 1. Sample random indices for events and quadrature nodes
            event_indices = torch.randperm(num_events, device=device)[:b_events]
            quad_indices = torch.randperm(num_quad, device=device)[:b_quad]
            
            # 2. Slice event data and basis functions
            batch_events_data = {
                'senders': events_data['senders'][event_indices],
                'receivers': events_data['receivers'][event_indices],
                'event_indices': torch.arange(b_events, device=device)
            }
            batch_phi_events = phi_events[event_indices]
            
            batch_phi_quad = phi_quad[quad_indices]
            batch_w_quad = w_quad[quad_indices]
            
            # 3. Compute log-likelihood components for the batch
            model.apply_anchoring_constraints()
            
            # Event intensity component
            if model.model_type != 'model3':
                X_ev = torch.mm(model.Cx, batch_phi_events.t())
                Y_ev = torch.mm(model.Cy, batch_phi_events.t())
                s = batch_events_data['senders']
                r = batch_events_data['receivers']
                idx = batch_events_data['event_indices']
                
                dist_ev = (X_ev[s, idx] - X_ev[r, idx])**2 + (Y_ev[s, idx] - Y_ev[r, idx])**2
                
                if model.model_type == 'model1':
                    log_lambdas = model.beta[s] + model.beta[r] - dist_ev
                else:
                    log_lambdas = model.beta - dist_ev
            else:
                s = batch_events_data['senders']
                r = batch_events_data['receivers']
                log_lambdas = model.beta[s] + model.beta[r]
                
            # Scale the event component to be an unbiased estimator of the full population
            term_events = torch.sum(log_lambdas) * (num_events / b_events)
            
            # Survival component
            lam_quad = model.forward_lambda_quadrature(batch_phi_quad)
            integral_mat = torch.sum(lam_quad * batch_w_quad, dim=2)
            mask = ~torch.eye(model.N, device=device, dtype=torch.bool)
            
            # Scale the survival component by the inverse fraction of the quadrature nodes sampled
            term_survival = torch.sum(integral_mat[mask]) * (num_quad / b_quad)
            
            log_lik = term_events - term_survival
        else:
            # Full-Batch mode
            log_lik = model.compute_log_likelihood(events_data, phi_events, phi_quad, w_quad)
        
        # Apply roughness, length, and ridge penalties
        if model.model_type != 'model3':
            reg_length = torch.trace(torch.mm(torch.mm(model.Cx, R), model.Cx.t())) + torch.trace(torch.mm(torch.mm(model.Cy, R), model.Cy.t()))
            reg_rough  = torch.trace(torch.mm(torch.mm(model.Cx, S), model.Cx.t())) + torch.trace(torch.mm(torch.mm(model.Cy, S), model.Cy.t()))
            reg_ridge  = torch.sum(model.Cx**2) + torch.sum(model.Cy**2)
            penalty = lam1 * reg_length + lam2 * reg_rough + lam3 * reg_ridge
        else:
            penalty = 0.0
            
        loss = -log_lik + penalty
        loss.backward()
        optimizer.step()
        
        model.apply_anchoring_constraints()
        
        # Profile updates: using full-batch for maximum baseline intercept stability
        model.profile_update_baselines(events_data, phi_quad, w_quad)
        
    return model.compute_log_likelihood(events_data, phi_events, phi_quad, w_quad).item()

import numpy as np
import torch
import torch.nn.functional as F

# ==========================================
# 5. INITIALIZATION HELPERS & METRICS
# ==========================================

def fit_static_poisson_lsm_paircentric(
    N, pairs, counts, model="model1",
    log_offset=0.0, n_iter=1000, lr=0.05, l2_reg=1e-2, device="cpu",
):
    """
    Fit a static Poisson latent-space model for a single time bin.

    The interaction term uses the SQUARED latent distance, matching the
    trajectory models  log lambda_ij = (beta terms) - ||z_i - z_j||^2.

    Intercepts are estimated JOINTLY with the geometry as nuisance
    parameters (so the recovered configuration is not distorted by node
    activity heterogeneity). They are returned only for diagnostics; the
    caller keeps the positions and initializes the trajectory-model
    intercepts separately.

    model : "model1" -> node-specific intercepts beta_i  (free vector, length N)
            "model2" -> single global intercept  beta    (free scalar)
    """
    dt = torch.float64

    # --- Anchoring ---
    # Node 0 fixed at the origin (0, 0).
    # Node 1 confined to the x-axis with its SIGN FREE: x_1 = (x1_param, 0),
    # x1_param in R (no softplus). This removes translation and continuous
    # rotation but leaves the full Klein reflection group
    # {diag(+-1, +-1)} as the residual per-bin gauge, resolved across bins
    # in Stage 2. Initialized at a nonzero value so node 1 does not start
    # on top of node 0 (a degenerate, near-collinear configuration).
    x1_param = torch.full((1,), 0.5, device=device, dtype=dt, requires_grad=True)

    # Free latent positions for nodes 2 .. N-1
    Z = (torch.randn(N - 2, 2, device=device, dtype=dt) * 0.1) if N > 2 else None
    params = [x1_param]
    if Z is not None:
        Z.requires_grad_(True)
        params.append(Z)

    # --- Intercept parameterization matched to the target model ---
    total_events = counts.sum().item()
    init_beta = np.log(max(total_events, 1.0) / (N * (N - 1)))
    if model == "model2":
        beta = torch.tensor(init_beta, device=device, dtype=dt, requires_grad=True)
    elif model == "model1":
        beta = torch.full((N,), init_beta, device=device, dtype=dt, requires_grad=True)
    else:
        raise ValueError("model must be 'model1' or 'model2'")
    params.append(beta)

    optimizer = torch.optim.Adam(params, lr=lr)
    i_idx, j_idx = pairs[:, 0], pairs[:, 1]

    for _ in range(n_iter):
        optimizer.zero_grad()

        X0 = torch.zeros(1, 2, device=device, dtype=dt)
        X1 = torch.cat([x1_param.view(1, 1), torch.zeros(1, 1, device=device, dtype=dt)], dim=1)
        X = torch.cat([X0, X1, Z], dim=0) if Z is not None else torch.cat([X0, X1], dim=0)

        # SQUARED Euclidean distance, consistent with the trajectory model
        diff = X[i_idx] - X[j_idx]
        D2 = (diff * diff).sum(dim=1)

        base = beta if model == "model2" else beta[i_idx] + beta[j_idx]
        log_lam = log_offset + base - D2
        lam = torch.exp(log_lam)

        # The factor 2.0 on the survival term (directed-channel bookkeeping)
        # and the log(T/2) offset are constants absorbed by the free
        # intercept; neither changes the recovered geometry.
        ll = (counts * log_lam - 2.0 * lam).sum()

        reg = 0.5 * l2_reg * (x1_param ** 2).sum()
        if Z is not None:
            reg = reg + 0.5 * l2_reg * (Z ** 2).sum()

        loss = -(ll - reg)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        X0 = torch.zeros(1, 2, device=device, dtype=dt)
        X1 = torch.cat([x1_param.view(1, 1), torch.zeros(1, 1, device=device, dtype=dt)], dim=1)
        X_final = torch.cat([X0, X1, Z], dim=0) if Z is not None else torch.cat([X0, X1], dim=0)
        beta_final = beta.detach().cpu().numpy()

    print(f"[static init] model={model}  beta diagnostic (discarded) = {np.round(beta_final, 3)}")
    return X_final.cpu().numpy(), beta_final


def compute_binned_static_initialization(
    N, pairs, event_pair, event_t, T=1.0, model="model1",
    device="cpu", n_iter=1000, lr=0.05, l2_reg=1e-2,
):
    """
    Split the data into two equal time bins, fit a model-matched static
    Poisson LSM in each (squared distance, intercepts as nuisance params),
    and align the second configuration to the first up to a reflection.

    Returns the two aligned static configurations (GEOMETRY ONLY).
    Pass model="model1" to initialize Model 1, model="model2" for Model 2.
    """
    log_offset = float(np.log(T / 2.0))

    mask1 = (event_t >= 0.0) & (event_t < T / 2.0)
    counts1 = torch.bincount(event_pair[mask1], minlength=pairs.shape[0]).to(device=device, dtype=torch.float64)

    mask2 = (event_t >= T / 2.0) & (event_t <= T)
    counts2 = torch.bincount(event_pair[mask2], minlength=pairs.shape[0]).to(device=device, dtype=torch.float64)

    X1, _ = fit_static_poisson_lsm_paircentric(
        N, pairs, counts1, model=model, log_offset=log_offset,
        n_iter=n_iter, lr=lr, l2_reg=l2_reg, device=device,
    )
    X2, _ = fit_static_poisson_lsm_paircentric(
        N, pairs, counts2, model=model, log_offset=log_offset,
        n_iter=n_iter, lr=lr, l2_reg=l2_reg, device=device,
    )

    # Stage 2: hold X1 fixed and reflect ONLY the second configuration over
    # the Klein four-group {diag(+-1, +-1)}: identity, reflect across the
    # x-axis (flip y), reflect across the y-axis (flip x), and their
    # composition (180-degree rotation). Pick the reflection minimizing the
    # total squared discrepancy to X1.
    options = [
        X2,                                        # identity
        np.stack([ X2[:, 0], -X2[:, 1]], axis=1),  # flip y  (reflect across x-axis)
        np.stack([-X2[:, 0],  X2[:, 1]], axis=1),  # flip x  (reflect across y-axis)
        np.stack([-X2[:, 0], -X2[:, 1]], axis=1),  # flip both (180-degree rotation)
    ]
    best_flip, min_dist = None, float("inf")
    for X2_flipped in options:
        d = np.sum((X1 - X2_flipped) ** 2)
        if d < min_dist:
            min_dist, best_flip = d, X2_flipped

    return X1, best_flip

def make_linear_trajectories_from_embeddings(X_start, X_end):
    N = X_start.shape[0]
    x_funcs, y_funcs = [None] * (N + 1), [None] * (N + 1)
    for i in range(1, N + 1):
        x0, y0 = X_start[i - 1, :]
        x1, y1 = X_end[i - 1, :]
        x_funcs[i] = lambda t, a0=x0, a1=x1: (1.0 - t) * a0 + t * a1
        y_funcs[i] = lambda t, a0=y0, a1=y1: (1.0 - t) * a0 + t * a1
    return x_funcs, y_funcs

def fit_beta_only_diagnostic(N: int, pairs: torch.Tensor, event_pair: torch.Tensor, T: float = 1.0, fp_max_iter: int = 500, fp_tol: float = 1e-10, fp_damping: float = 0.5, device=None, dtype=torch.float64) -> dict:
    if device is None: device = pairs.device
    N_k, N_pair = torch.zeros(N, device=device, dtype=dtype), torch.zeros(pairs.size(0), device=device, dtype=dtype)
    if event_pair.numel() > 0: N_pair.scatter_add_(0, event_pair, torch.ones(event_pair.numel(), device=device, dtype=dtype))
    N_k.scatter_add_(0, pairs[:, 0], N_pair)
    N_k.scatter_add_(0, pairs[:, 1], N_pair)
    
    log_N, log_T, eye_mask = torch.log(N_k.clamp_min(1e-30)), float(np.log(T)), torch.eye(N, device=device, dtype=torch.bool)
    beta = torch.zeros(N, device=device, dtype=dtype)
    
    for _ in range(fp_max_iter):
        beta_mat = beta.unsqueeze(0).expand(N, -1).clone()
        beta_mat[eye_mask] = float("-inf")
        beta_new = (1.0 - fp_damping) * beta + fp_damping * (log_N - log_T - torch.logsumexp(beta_mat, dim=1))
        if (beta_new - beta).abs().max().item() < fp_tol: break
        beta = beta_new
    return {"beta": beta.detach()}

def reconstruct_trajectories(Cx, Cy, model, n_grid=200):
    with torch.no_grad():
        t_grid = torch.linspace(0, 1, steps=n_grid, device=Cx.device, dtype=Cx.dtype)
        Phi_grid, _, _ = evaluate_bspline_basis_and_derivatives(t_grid, model.K, 1.0)
        return (t_grid.cpu().numpy(), 
                torch.mm(Cx, Phi_grid.t()).cpu().numpy(), 
                torch.mm(Cy, Phi_grid.t()).cpu().numpy())

def evaluate_true_trajectories(x_funcs, y_funcs, N, n_grid=200):
    t_grid = np.linspace(0, 1, n_grid)
    X, Y = np.zeros((N, n_grid)), np.zeros((N, n_grid))
    for i in range(1, N + 1):
        for j, t in enumerate(t_grid):
            X[i-1, j], Y[i-1, j] = x_funcs[i](t), y_funcs[i](t)
    return t_grid, X, Y

def plot_true_trajectories(X_true, Y_true, title="True 2D trajectories", out_dir=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    for i in range(X_true.shape[0]): ax.plot(X_true[i, :], Y_true[i, :], alpha=0.3)
    ax.set_title(title)
    if out_dir is not None: plt.savefig(Path(out_dir) / "true_trajectories.png")
    plt.close(fig)

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl

# ---- Global style for journal-quality figures ----
mpl.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "font.family": "serif",   # matches LaTeX manuscript body text; switch to "sans-serif" if journal prefers
    "savefig.dpi": 300,
    "figure.dpi": 150,
})

def square_limits(xlim, ylim, pad=0.0):
    """Expand the shorter axis so x and y spans are equal (needed for a truly
    square, non-distorting equal-aspect plot). `pad` adds a fractional margin."""
    xc = 0.5 * (xlim[0] + xlim[1])
    yc = 0.5 * (ylim[0] + ylim[1])
    span = max(xlim[1] - xlim[0], ylim[1] - ylim[0]) * (1 + pad)
    h = span / 2.0
    return (xc - h, xc + h), (yc - h, yc + h)
 
def shared_limits(datasets, pad=0.05):
    """Compute one common (xlim, ylim) covering every (X, Y) pair so all six
    panels share identical axes. `datasets` is an iterable of (X, Y) arrays."""
    xs = np.concatenate([np.ravel(X) for X, _ in datasets])
    ys = np.concatenate([np.ravel(Y) for _, Y in datasets])
    xlim = (float(xs.min()), float(xs.max()))
    ylim = (float(ys.min()), float(ys.max()))
    return square_limits(xlim, ylim, pad=pad)

def plot_trajectories(X_est, Y_est, title="Estimated", 
                      saved_title="estimated_trajectories",out_dir=None,
                      xlim=None, ylim=None):
    """
    X_est, Y_est: array of shape (2 * num_replicates, T)
        rows [0 : num_replicates]      -> node 1 (fixed at origin)
        rows [num_replicates : 2*R]    -> node 2 (moving)
    """
    n_rows = X_est.shape[0]

    fig, ax = plt.subplots(figsize=(6, 6))

    # --- All rows: moving-node trajectories, default color cycle, slightly thicker lines ---
    for i in range(n_rows):
        ax.plot(X_est[i, :], Y_est[i, :], alpha=0.5, linewidth=3, zorder=2)
        # mark the starting point of each replicate (light, small)
        ax.plot(X_est[i, 0], Y_est[i, 0], marker='o', markersize=3.2,
                 color='0.3', alpha=0.6, zorder=3)

    # --- Node 1: fixed at origin, shown as a single solid red marker ---
    ax.plot(0, 0, marker='o', markersize=10, color='red',
             markeredgecolor='black', markeredgewidth=0.8,
             linestyle='none', zorder=5) #, label='Node 1 (fixed at origin)'

    # --- Axis labels ---
    ax.set_xlabel(r"$x$", fontsize=22)
    ax.set_ylabel(r"$y$", fontsize=22)
    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.set_title(title, fontsize=26)

    # --- Equal aspect ratio for spatial data ---
    ax.set_aspect('equal', adjustable='box')

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    # --- Keep box (all spines), no grid ---
    ax.grid(False)

    ax.legend(loc='best', frameon=False, fontsize=11)

    fig.tight_layout()

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{saved_title}.png",
                    dpi=300, bbox_inches='tight')
        fig.savefig(out_dir / f"{saved_title}.pdf",
                    bbox_inches='tight')  # vector version for the manuscript

    plt.close(fig)
    return fig

def plot_true_vs_estimated(X_true, Y_true, X_est, Y_est, title="Comparison", out_dir=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    for i in range(min(X_true.shape[0], 20)):
        ax.plot(X_true[i, :], Y_true[i, :], 'k-')
        ax.plot(X_est[i, :], Y_est[i, :], 'r--')
    if out_dir is not None: plt.savefig(Path(out_dir) / "true_vs_estimated.png")
    plt.close(fig)

def distance_imse_rmse(x_funcs, y_funcs, Cx, Cy, model, n_grid=400):
    _, X_est, Y_est = reconstruct_trajectories(Cx, Cy, model, n_grid=n_grid)
    _, X_true, Y_true = evaluate_true_trajectories(x_funcs, y_funcs, model.N, n_grid=n_grid)
    sq_err, total = 0.0, 0
    per_pair, pairs = [], []
    for i in range(model.N):
        for j in range(i + 1, model.N):
            dt = np.sqrt((X_true[i] - X_true[j])**2 + (Y_true[i] - Y_true[j])**2)
            de = np.sqrt((X_est[i] - X_est[j])**2 + (Y_est[i] - Y_est[j])**2)
            err = np.mean((dt - de)**2)
            per_pair.append(np.sqrt(err))
            pairs.append((i, j))
            sq_err += np.sum((dt - de)**2)
            total += n_grid
    return {"rmse_d": np.sqrt(sq_err / total), "per_pair_rmse": np.array(per_pair), "pairs_used": pairs}

# ==========================================
# HELPER FUNCTIONS FOR DISTANCE EVALUATION
# ==========================================

def _pair_distance_curve(X: np.ndarray, Y: np.ndarray, i: int, j: int) -> np.ndarray:
    """Computes Euclidean distance trajectory across time for 1-indexed nodes i and j."""
    return np.sqrt((X[i - 1] - X[j - 1]) ** 2 + (Y[i - 1] - Y[j - 1]) ** 2)

def _rmse_riemann(d_est: np.ndarray, d_true: np.ndarray, t: np.ndarray) -> float:
    """Computes normalized integrated RMSE between estimated and true distance trajectories."""
    dt = np.diff(t)
    T = t[-1] - t[0]
    if T <= 0:
        return float(np.sqrt(np.mean((d_est - d_true) ** 2)))
    sq_err = (d_est[:-1] - d_true[:-1]) ** 2
    return float(np.sqrt(np.sum(sq_err * dt) / T))

# ==========================================
# MAIN PLOTTING DRIVER
# ==========================================
def plot_all_pair_distances_true_vs_est(
    x_funcs: Dict,
    y_funcs: Dict,
    Cx: torch.Tensor,
    Cy: torch.Tensor,
    model,
    n_grid: int = 400,
    cols: int = 3,
    figsize: Tuple[float, float] = (6.5, 6.5),
    suptitle: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    max_plots_per_fig: Optional[int] = None,
    focus_nodes: Optional[List[int]] = None,
    pairs: Optional[List[Tuple[int, int]]] = None,
    top_k_by_rmse: Optional[int] = None,
    equalize_ylim: Optional[str] = None,  # None removes vertical blank space
    show_rmse_in_title: bool = True,
    sort_by_rmse: bool = False,
    max_pairs_to_plot: int = 150,
    seed: int = 0,
) -> List[plt.Figure]:
    """Plots true vs estimated pairwise continuous distances.

    Supports both multi-page exploratory plotting (pairs=None) and
    publication-ready single page layouts (pairs=[...]).
    """
    N = model.N

    # ------------------------------------------------------------
    # 0) Precompute continuous trajectory arrays
    # ------------------------------------------------------------
    t_true, X_true, Y_true = evaluate_true_trajectories(
        x_funcs, y_funcs, N, n_grid=n_grid
    )
    t_est, X_est, Y_est = reconstruct_trajectories(
        Cx, Cy, model, n_grid=n_grid
    )

    # ------------------------------------------------------------
    # 1) Build & filter node pair list
    # ------------------------------------------------------------
    if pairs is None:
        pairs_all = list(itertools.combinations(range(1, N + 1), 2))
        is_custom = False
        # Sample random pairs if combinations exceed limit
        if len(pairs_all) > max_pairs_to_plot:
            random.seed(seed)
            pairs_all = random.sample(pairs_all, max_pairs_to_plot)
    else:
        pairs_all = list(pairs)
        is_custom = True

    if focus_nodes is not None and len(focus_nodes) > 0:
        focus_set = set(focus_nodes)
        pairs_all = [
            (i, j)
            for (i, j) in pairs_all
            if (i in focus_set) or (j in focus_set)
        ]

    if len(pairs_all) == 0:
        print("No pairs to plot after filtering.")
        return []

    # ------------------------------------------------------------
    # 2) Compute distance curves & RMSE
    # ------------------------------------------------------------
    data = []
    for i, j in pairs_all:
        d_true = _pair_distance_curve(X_true, Y_true, i, j)
        d_est = _pair_distance_curve(X_est, Y_est, i, j)
        rmse = _rmse_riemann(d_est, d_true, t_true)
        ymin = float(min(d_true.min(), d_est.min()))
        ymax = float(max(d_true.max(), d_est.max()))
        data.append({
            "pair": (i, j),
            "d_true": d_true,
            "d_est": d_est,
            "rmse": rmse,
            "ymin": ymin,
            "ymax": ymax,
        })

    # Sort descending by RMSE if requested
    if sort_by_rmse:
        data.sort(key=lambda r: r["rmse"], reverse=True)

    if top_k_by_rmse is not None:
        data = data[:top_k_by_rmse]

    n_pairs = len(data)
    if n_pairs == 0:
        print("No pairs remaining to plot.")
        return []

    # ------------------------------------------------------------
    # 3) Setup Layout & Pagination
    # ------------------------------------------------------------
    if max_plots_per_fig is None:
        plots_per_fig = len(data) if is_custom else 15
    else:
        plots_per_fig = max(1, int(max_plots_per_fig))

    cols = max(1, int(cols))
    n_pages = math.ceil(n_pairs / plots_per_fig)

    if equalize_ylim == "global":
        global_ymin = min(d["ymin"] for d in data)
        global_ymax = max(d["ymax"] for d in data)
        pad = 0.05 * (global_ymax - global_ymin + 1e-12)
        global_ylim = (global_ymin - pad, global_ymax + pad)
    else:
        global_ylim = None

    figs = []

    # ------------------------------------------------------------
    # 4) Render Figures
    # ------------------------------------------------------------
    for page in range(n_pages):
        start_idx = page * plots_per_fig
        end_idx = min((page + 1) * plots_per_fig, n_pairs)
        chunk = data[start_idx:end_idx]
        if not chunk:
            continue

        if equalize_ylim == "per_fig":
            ymin = min(d["ymin"] for d in chunk)
            ymax = max(d["ymax"] for d in chunk)
            pad = 0.05 * (ymax - ymin + 1e-12)
            fig_ylim = (ymin - pad, ymax + pad)
        else:
            fig_ylim = global_ylim

        rows = math.ceil(len(chunk) / cols)

        # Use explicitly provided figsize for custom pairs; otherwise scale automatically
        cur_figsize = figsize if is_custom else (3.0 * cols, 2.5 * rows)

        fig, axes = plt.subplots(
            rows, cols, figsize=cur_figsize, sharex=True, sharey=False
        )

        # Ensure uniform 2D numpy array layout
        axes_grid = np.atleast_2d(axes)
        if axes_grid.shape[0] != rows and axes_grid.shape[1] == rows:
            axes_grid = axes_grid.T
        elif axes_grid.size == rows * cols:
            axes_grid = axes_grid.reshape(rows, cols)

        for ax_idx, rec in enumerate(chunk):
            r, c = divmod(ax_idx, cols)
            ax = axes_grid[r, c]

            # Thicker lines for visibility
            ax.plot(
                t_true,
                rec["d_true"],
                lw=3,
                color="black",
                label="True",
                zorder=2,
            )
            ax.plot(
                t_est,
                rec["d_est"],
                lw=2.8,
                ls="--",
                color="crimson",
                label="Estimated",
                zorder=3,
            )

            # Concise title format: "XX-XX | RMSE"
            i, j = rec["pair"]
            if show_rmse_in_title:
                title_str = f"{i}-{j} | {rec['rmse']:.3f}"
            else:
                title_str = f"{i}-{j}"

            ax.set_title(title_str, fontsize=18, fontweight="bold", pad=3)

            # Tight vertical limits per plot (eliminates vertical whitespace)
            if fig_ylim is not None:
                ax.set_ylim(*fig_ylim)
            else:
                local_min = min(rec["d_true"].min(), rec["d_est"].min())
                local_max = max(rec["d_true"].max(), rec["d_est"].max())
                pad = 0.08 * (local_max - local_min + 1e-12)
                ax.set_ylim(local_min - pad, local_max + pad)

            # Compact labels and formatting
            ax.tick_params(axis="both", which="major", labelsize=9)
            ax.set_ylabel("")  # Omit Y-label to maximize width

            if r == rows - 1:
                ax.set_xlabel("Time", fontsize=18, fontweight="semibold")

        # Hide unused subplot slots on remaining pages
        total_slots = rows * cols
        for k in range(len(chunk), total_slots):
            r, c = divmod(k, cols)
            axes_grid[r, c].axis("off")

        # Shared upper legend
        handles, labels = axes_grid[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=20,
            bbox_to_anchor=(0.5, 1.10),
        )

        if suptitle:
            title_text = (
                f"{suptitle} (Page {page + 1}/{n_pages})"
                if n_pages > 1
                else suptitle
            )
            fig.suptitle(title_text, y=1.05, fontsize=20, fontweight="bold")

        plt.tight_layout()

        # Save output file
        if save_path is not None:
            p = Path(save_path)
            if p.suffix:
                out_dir_path = p.parent
                out_dir_path.mkdir(parents=True, exist_ok=True)
                out_file = (
                    out_dir_path / f"{p.stem}_page{page + 1}{p.suffix}"
                    if n_pages > 1
                    else p
                )
            else:
                p.mkdir(parents=True, exist_ok=True)
                out_file = p / f"pair_distances_page{page + 1}.pdf"

            fig.savefig(out_file, dpi=300, bbox_inches="tight")
            print(f"Saved figure: {out_file}")

        figs.append(fig)

    return figs
          
def plot_trajectories_with_anchors(X_est, Y_est, title="Estimated Trajectories", out_dir=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # 1. Plot background nodes (indices 2 to N-1) with low opacity
    for i in range(2, X_est.shape[0]):
        ax.plot(X_est[i, :], Y_est[i, :], color='gray', alpha=0.15)
        
    # 2. Highlight Node 1 (Origin) using a thick, highly visible red marker
    ax.plot(X_est[0, :], Y_est[0, :], 'ro', markersize=10, label="Node 1 (Origin Anchor)", zorder=5)
    
    # 3. Highlight Node 2 (X-axis) using a thick blue line
    ax.plot(X_est[1, :], Y_est[1, :], color='blue', linewidth=3, label="Node 2 (Axis Anchor)", zorder=4)
    
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.axvline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_title(title)
    ax.legend()
    
    if out_dir is not None: 
        plt.savefig(Path(out_dir) / "estimated_trajectories_highlighted.png", dpi=300)
    plt.close(fig)