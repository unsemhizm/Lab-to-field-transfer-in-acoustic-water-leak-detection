"""Linear models on the GPU.

Three solvers are kept because the paper's numbers were produced with all three; changing a
solver changes the fourth decimal of some results. Each function documents which experiments
use it.

* :func:`fit_logistic`            exact Newton-IRLS, class-balanced weights; with ``prior=`` it solves
                                  LR-PRIOR with :func:`fit_lr_prior_lbfgsb` instead (see below).
                                  Experiments 66, 75, 77 (``max_iter=10, intercept_reg=1e-5``) and the
                                  experiment-67 variant (``max_iter=9, intercept_reg=1e-6, solver='cholesky'``).
* :func:`fit_logistic_lbfgs`      L-BFGS on the same balanced objective; split ladder (experiments 65, 68).
* :func:`fit_lr_prior_lbfgsb`     float64 L-BFGS-B LR-PRIOR on 256-d ResNet features (experiment 67).
* :class:`PannsLabPrior`          LR-PRIOR on PANNs embeddings with the experiment 61-63 numerics
                                  (sklearn float64 lab head + L-BFGS-B); Table D2, Table 6, Fig. 10c.

LR-PRIOR (Eq. 1 of the paper) replaces the usual ridge penalty by (lambda/2)||w - w_lab||^2, so the
field model stays close to the lab decision direction; the intercept is free and starts at b_lab.

Why LR-PRIOR never uses the undamped Newton step: the field windows lie far from the lab data, so at
the lab starting point the predictions saturate, the curvature of the (almost unpenalised) intercept
vanishes and the first Newton step sends the intercept to ~1e4 (all scores 1.0, AUC 0.5). This was
found in the independent re-run (December 2026). The paper's LR-PRIOR values (Table D2, Table 6,
Figure 10c) equal the converged L-BFGS-B solution of experiments 61-63 to four decimals, so
``fit_logistic(prior=...)`` now calls the same L-BFGS-B solver. A second re-run on the original
RTX 4050 showed that, in 2048-d with a few field sites, the third decimal also depends on how the lab
head is fitted (float32 Newton vs. float64 sklearn); the PANNs scripts therefore use
:class:`PannsLabPrior`, which reproduces the reference values exactly.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit


# --------------------------------------------------------------------------- scaling
def standardize_fit(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Column mean and (population) standard deviation, floored at 1e-6."""
    mu = X.mean(dim=0, keepdim=True)
    sd = X.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return mu, sd


def balanced_weights(y: torch.Tensor) -> torch.Tensor:
    """n / (2 n_c) per sample: both classes carry the same total weight."""
    n = y.shape[0]
    n1 = y.sum().clamp_min(1.0)
    n0 = (n - n1).clamp_min(1.0)
    return torch.where(y == 1.0, n / (2.0 * n1), n / (2.0 * n0))


# --------------------------------------------------------------------------- Newton-IRLS
def fit_logistic(X: torch.Tensor, y: torch.Tensor, C: float = 0.01, *, prior: tuple | None = None,
                 max_iter: int = 10, intercept_reg: float = 1e-5, solver: str = "solve"):
    """Balanced L2 logistic regression by Newton-IRLS on standardised inputs.

    Without ``prior`` the objective is  sum_i a_i l_i + (1 / (2 C n)) ||w||^2  with a_i = w_i / n.
    With ``prior=(w_lab, b_lab, lam)`` it is  sum_i a_i l_i + (lam / 2) ||w - w_lab||^2  with
    a_i = w_i / sum(w) (LR-PRIOR); the iteration starts from the lab solution.

    ``solver='solve'`` uses the Woodbury identity when n < d (exact, cheaper for few samples);
    ``solver='cholesky'`` always factorises the (d+1) x (d+1) Hessian.
    Returns (w, b) with w on the device and b as a Python float.
    """
    dev = X.device
    if prior is not None:                     # converged LR-PRIOR (see module docstring)
        w0, b0, lam = prior
        w, b = fit_lr_prior_lbfgsb(X.detach().cpu().numpy(), y.detach().cpu().numpy(),
                                   w0.detach().cpu().numpy().reshape(-1), float(b0), float(lam), maxiter=500)
        return torch.as_tensor(w, dtype=torch.float32, device=dev), b
    n, d = X.shape
    Xf, yf = X.to(torch.float32), y.to(torch.float32)
    sw = balanced_weights(yf)
    Xa = torch.cat([Xf, torch.ones((n, 1), dtype=torch.float32, device=dev)], dim=1)

    if prior is not None:
        w0, b0, lam = prior
        alpha = sw / sw.sum()
        theta = torch.cat([w0.to(torch.float32).reshape(d), torch.tensor([float(b0)], dtype=torch.float32, device=dev)])
        reg = torch.cat([torch.full((d,), float(lam), dtype=torch.float32, device=dev),
                         torch.tensor([intercept_reg], dtype=torch.float32, device=dev)])
    else:
        alpha = sw / float(n)
        theta = torch.zeros((d + 1,), dtype=torch.float32, device=dev)
        reg = torch.cat([torch.full((d,), 1.0 / (float(C) * float(n)), dtype=torch.float32, device=dev),
                         torch.tensor([intercept_reg], dtype=torch.float32, device=dev)])
    theta0 = theta.clone()
    inv_reg = 1.0 / reg
    use_woodbury = solver == "solve" and n < d
    eye_n = torch.eye(n, dtype=torch.float32, device=dev) if use_woodbury else None

    for _ in range(max_iter):
        p = torch.sigmoid((Xa @ theta).clamp(-25.0, 25.0))
        grad = Xa.T @ (alpha * (p - yf)) + reg * (theta - theta0)
        U = Xa * torch.sqrt((alpha * p * (1.0 - p)).clamp_min(1e-8)).unsqueeze(1)
        if use_woodbury:
            # (U'U + R)^-1 g = R^-1 g - R^-1 U' (I + U R^-1 U')^-1 U R^-1 g
            rg = inv_reg * grad
            U_r = U * inv_reg.unsqueeze(0)
            step = rg - U_r.T @ torch.linalg.solve(eye_n + U_r @ U.T, U @ rg)
        else:
            H = U.T @ U
            H.diagonal().add_(reg)
            if solver == "cholesky":
                step = torch.cholesky_solve(grad.unsqueeze(1), torch.linalg.cholesky(H)).squeeze(1)
            else:
                step = torch.linalg.solve(H, grad)
        theta = theta - step
        if float(torch.amax(torch.abs(step)).item()) < 1e-4:
            break
    return theta[:-1], float(theta[-1].item())


def predict_logistic(X: torch.Tensor, w: torch.Tensor, b: float) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid((X @ w).clamp(-30.0, 30.0) + b).cpu().numpy()


def fit_predict_standardized(X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor, C: float, **kw):
    """Standardise on the training rows, fit, and score the test rows. Returns (p, w, b, mu, sd)."""
    mu, sd = standardize_fit(X_tr)
    w, b = fit_logistic((X_tr - mu) / sd, y_tr, C=C, **kw)
    return predict_logistic((X_te - mu) / sd, w, b), w, b, mu, sd


# Settings of the experiment-67 solver (common-band LOEO, transfer and 2x2 symmetry)
EXP67_SOLVER = dict(max_iter=9, intercept_reg=1e-6, solver="cholesky")


# --------------------------------------------------------------------------- L-BFGS variants
def fit_logistic_lbfgs(X_tr, y_tr, X_te, C: float = 0.1, device=None, seed: int = 42) -> np.ndarray:
    """Balanced L2 logistic regression by full-batch L-BFGS (split ladder, experiment 65)."""
    torch.manual_seed(seed)
    Xtr = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    ytr = torch.as_tensor(y_tr, dtype=torch.float32, device=device)
    Xte = torch.as_tensor(X_te, dtype=torch.float32, device=device)
    mu, sd = standardize_fit(Xtr)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    n = len(ytr)
    sw = balanced_weights(ytr)
    w = torch.zeros((Xtr.shape[1], 1), dtype=torch.float32, device=device, requires_grad=True)
    b = torch.zeros((1,), dtype=torch.float32, device=device, requires_grad=True)
    reg = 1.0 / (C * n)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=150, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = (Xtr @ w).squeeze(1) + b
        loss = (F.binary_cross_entropy_with_logits(logits, ytr, reduction="none") * sw).mean() + 0.5 * reg * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return torch.sigmoid((Xte @ w).squeeze(1) + b).cpu().numpy()


def fit_lr_prior_lbfgsb(X, y, w0, b0, lam: float = 0.1, maxiter: int | None = None):
    """LR-PRIOR in float64 with scipy L-BFGS-B.

    Experiment 67 (256-d ResNet features) uses scipy's default iteration limit; the 2048-d PANNs
    callers use ``maxiter=500``, as experiments 61-63 did.
    """
    X, y, w0 = np.asarray(X, np.float64), np.asarray(y, np.float64), np.asarray(w0, np.float64)
    n = len(y)
    n1, n0 = max(y.sum(), 1.0), max(n - y.sum(), 1.0)
    alpha = np.where(y == 1.0, n / (2.0 * n1), n / (2.0 * n0))
    alpha = alpha / alpha.sum()

    def objective(wb):
        w, b = wb[:-1], wb[-1]
        z = X @ w + b
        p = expit(z)
        loss = np.sum(alpha * (np.logaddexp(0.0, z) - y * z)) + 0.5 * lam * np.sum((w - w0) ** 2)
        return loss, np.append(X.T @ (alpha * (p - y)) + lam * (w - w0), float(np.sum(alpha * (p - y))))

    res = minimize(objective, np.append(w0, float(b0)), jac=True, method="L-BFGS-B",
                   options=None if maxiter is None else {"maxiter": maxiter})
    return res.x[:-1], float(res.x[-1])


class PannsLabPrior:
    """LR-PRIOR on PANNs embeddings exactly as experiments 61-63 computed it (Table D2, Table 6, Fig. 10c).

    Lab head: sklearn StandardScaler + LogisticRegression(C=0.01, max_iter=5000), balanced sample
    weights, float64. Field fit: L-BFGS-B (maxiter=500) on (lam/2)||w - w_lab||^2 plus the balanced,
    normalised log-loss, field windows scaled with the lab scaler. LR-PRIOR in 2048-d with a few field
    sites is ill-conditioned, so small numerical differences in the prior (a float32 Newton lab head)
    move the third decimal; this class removes them. Verified in December 2026: it reproduces
    0.8512 / 0.9266 / 0.9365 (1+1 / 1+2 / 2+2) of the reference to four decimals.
    """

    def __init__(self, X_lab, y_lab, C: float = 0.01, seed: int = 42):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.utils.class_weight import compute_sample_weight
        X_lab, y_lab = _np64(X_lab), _np64(y_lab).astype(int)
        self.scaler = StandardScaler().fit(X_lab)
        lab = LogisticRegression(C=C, max_iter=5000, random_state=seed).fit(
            self.scale(X_lab), y_lab, sample_weight=compute_sample_weight("balanced", y_lab))
        self.w, self.b = lab.coef_[0], float(lab.intercept_[0])

    def scale(self, X) -> np.ndarray:
        return np.nan_to_num(self.scaler.transform(_np64(X)))

    def fit_predict(self, X_tr, y_tr, X_te, lam: float = 0.1, maxiter: int = 500) -> np.ndarray:
        from sklearn.utils.class_weight import compute_sample_weight
        Xs, y = self.scale(X_tr), _np64(y_tr)
        a = compute_sample_weight("balanced", y.astype(int))
        a = a / a.sum()

        def objective(theta):
            w, b = theta[:-1], theta[-1]
            z = Xs @ w + b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            dw = w - self.w
            return (float(np.sum(a * (np.logaddexp(0, z) - y * z)) + 0.5 * lam * dw @ dw),
                    np.append(Xs.T @ (a * (p - y)) + lam * dw, np.sum(a * (p - y))))

        th = minimize(objective, np.append(self.w, self.b), jac=True, method="L-BFGS-B",
                      options={"maxiter": maxiter}).x
        return 1.0 / (1.0 + np.exp(-np.clip(self.scale(X_te) @ th[:-1] + th[-1], -30, 30)))


def _np64(a) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.float64)


# --------------------------------------------------------------------------- unlabelled alignment
def coral_align(X_src: np.ndarray, X_tgt: np.ndarray, shrink: float = 1e-2, device=None) -> np.ndarray:
    """CORAL (Sun et al., 2016): whiten the target covariance and recolour it with the source covariance.

    Both covariances are shrunk towards a scaled identity (``shrink``) so the matrix square roots exist.
    """
    Xs = torch.as_tensor(X_src, dtype=torch.float32, device=device)
    Xt = torch.as_tensor(X_tgt, dtype=torch.float32, device=device)
    mu_s, mu_t = Xs.mean(dim=0, keepdim=True), Xt.mean(dim=0, keepdim=True)
    Xsc, Xtc = Xs - mu_s, Xt - mu_t
    d = Xs.shape[1]
    eye = torch.eye(d, dtype=torch.float32, device=device)
    Cs = (Xsc.T @ Xsc) / max(len(Xs) - 1, 1)
    Ct = (Xtc.T @ Xtc) / max(len(Xt) - 1, 1)
    Cs = (1.0 - shrink) * Cs + shrink * (torch.trace(Cs) / d) * eye
    Ct = (1.0 - shrink) * Ct + shrink * (torch.trace(Ct) / d) * eye
    es, Vs = torch.linalg.eigh(Cs)
    et, Vt = torch.linalg.eigh(Ct)
    Cs_half = (Vs * torch.sqrt(es.clamp_min(1e-6)).unsqueeze(0)) @ Vs.T
    Ct_inv_half = (Vt * torch.rsqrt(et.clamp_min(1e-6)).unsqueeze(0)) @ Vt.T
    return (Xtc @ Ct_inv_half @ Cs_half + mu_s).cpu().numpy()
