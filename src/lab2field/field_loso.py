"""Field-only leave-one-site-out (LOSO) engine for the 18 hydrophone sites.

Used by the nested LOSO of Figure 10b (experiments/05_adaptation/nested_loso.py) and the label
permutation check of Section 3.6 (experiments/06_appendix/permutation_sanity.py).

Leak-safety rules
  * every augmentation is derived from ONE recording (time shift, gain, pitch, noise injection);
    copies are precomputed per recording and used in a fold only if that recording's site is a
    training site; test sites are always scored on their original windows;
  * mixup, scalers and models are fitted inside each fold on training rows only.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy.signal import resample
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from . import caches, data, dsp, features, metrics

AUG_TYPES = ["shift", "gain", "pitch", "nsynth", "nlab"]
N_SEEDS = 5
XGB_PARAMS = dict(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  random_state=42, eval_metric="logloss", verbosity=0, n_jobs=1)


# --------------------------------------------------------------------------- per-recording augmentation
def augment(x: np.ndarray, kind: str, rng: np.random.Generator, noise_pool) -> np.ndarray:
    if kind == "orig":
        return x
    if kind == "shift":                       # drop 0-0.5 s at the start -> new window alignment
        off = rng.integers(1, dsp.SR // 2)
        return np.concatenate([x[off:], x[:off]])
    if kind == "gain":
        return x * 10 ** (rng.uniform(-10, 10) / 20)
    if kind == "pitch":                       # all frequencies scaled by f
        f = rng.uniform(0.95, 1.05)
        return resample(x, int(round(len(x) / f)))
    if kind in ("nsynth", "nlab"):
        n = len(x)
        if kind == "nsynth":
            noise = dsp.synth_background(rng, n)
        else:
            src = noise_pool[rng.integers(len(noise_pool))]
            i = rng.integers(0, len(src) - n)
            noise = src[i:i + n] / (src[i:i + n].std() + 1e-12)
        snr = rng.uniform(0, 20)
        return x + noise * np.sqrt(np.mean(dsp.bandpass(x) ** 2) / 10 ** (snr / 10))
    raise ValueError(kind)


def job_rng(rec_index: int, kind: str, seed: int) -> np.random.Generator:
    """Generator of one (recording, augmentation, seed) job; the original copy uses seed 0."""
    return np.random.default_rng(1000 * seed + rec_index * 7 + AUG_TYPES.index(kind) if kind != "orig" else 0)


def bank_jobs(n_recordings: int) -> list[tuple[int, str, int]]:
    return [(ri, "orig", 0) for ri in range(n_recordings)] + \
           [(ri, k, s) for ri in range(n_recordings) for k in AUG_TYPES for s in range(N_SEEDS)]


# --------------------------------------------------------------------------- data access
class FieldData:
    """Feature bank plus the lab training sets used for stacking and joint training."""

    def __init__(self):
        bank = caches.load_field_bank()
        jobs = bank.jobs
        self.rec_y, self.rec_site, self.rec_sr = bank.rec_y, bank.rec_site, bank.rec_sr
        self.blocks = {}
        for key, X, j in (("hand", bank.hand_X, bank.hand_job), ("panns", bank.panns_X, bank.panns_job)):
            self.blocks[key] = dict(X=X, rec=jobs[j, 0], aug=jobs[j, 1], seed=jobs[j, 2])
        X, y, split = caches.load_lab_hand()
        tr = split == "train"
        self.lab_hand = (X[tr], y[tr])
        win = caches.load_windows()
        m = win.mask(domain="lab", split="train", kind="clean")
        self.lab_panns = (caches.load_panns()[m], win.meta.y.to_numpy()[m])
        self._lab_models = {}

    def sites(self):
        names = sorted(set(self.rec_site))
        y = {s: int(self.rec_y[self.rec_site == s][0]) for s in names}
        return names, y, {s: data.is_8092_site(s) for s in names}

    def lab_model(self, kind: str):
        """Lab-only model used as an extra input in the stacking configurations."""
        if kind not in self._lab_models:
            if kind == "panns":
                X, y = self.lab_panns
                s = StandardScaler().fit(X)
                m = LogisticRegression(C=0.01, max_iter=5000).fit(s.transform(X), y, sample_weight=compute_sample_weight("balanced", y))
            else:
                X, y = self.lab_hand
                X = X[:, features.F68]
                s = StandardScaler().fit(X)
                m = XGBClassifier(**XGB_PARAMS).fit(np.nan_to_num(s.transform(X)), y, sample_weight=compute_sample_weight("balanced", y))
            self._lab_models[kind] = (s, m)
        return self._lab_models[kind]


_DATA: FieldData | None = None


def field_data() -> FieldData:
    """Process-wide singleton (joblib workers load it once from the cache instead of receiving a copy)."""
    global _DATA
    if _DATA is None:
        _DATA = FieldData()
    return _DATA


# --------------------------------------------------------------------------- one fold
def fold_score(cfg: dict, train_sites, test_site: str, seed: int) -> float:
    """Train on ``train_sites`` (+ options in cfg) and return the mean P(leak) of the test site.

    cfg keys: feat ('INV' | 'F68' | 'PANNs' | 'FUSION'), augs (list of AUG_TYPES), mixup (bool),
    stack (bool), lab_w (weight of lab rows relative to field rows), scope ('W8092x3'), C, balance.
    """
    if cfg["feat"] == "FUSION":
        return (fold_score({**cfg, "feat": "INV"}, train_sites, test_site, seed)
                + fold_score({**cfg, "feat": "PANNs"}, train_sites, test_site, seed)) / 2
    D = field_data()
    kind = "panns" if cfg["feat"] == "PANNs" else "hand"
    B = D.blocks[kind]
    cols = slice(None) if kind == "panns" else (features.F68 if cfg["feat"] == "F68" else features.INV)
    site_of, y_of = D.rec_site[B["rec"]], D.rec_y[B["rec"]]
    rng = np.random.default_rng(seed)

    tr_site = np.isin(site_of, train_sites)
    orig = B["aug"] == -1
    m_tr = tr_site & orig
    for k in cfg.get("augs", []):
        m_tr |= tr_site & (B["aug"] == AUG_TYPES.index(k)) & (B["seed"] == seed)
    m_te = (site_of == test_site) & orig

    Xtr, ytr = B["X"][m_tr][:, cols], y_of[m_tr]
    w = compute_sample_weight("balanced", ytr) if cfg.get("balance", True) else np.ones(len(ytr))
    if cfg.get("scope") == "W8092x3":
        w = w * np.where([data.is_8092_site(s) for s in site_of[m_tr]], 3.0, 1.0)
    Xte = B["X"][m_te][:, cols]

    if cfg.get("mixup"):
        mx, my = [], []
        for c in (0, 1):
            idx = np.where(ytr == c)[0]
            n = len(idx) // 2
            a, b = rng.choice(idx, n), rng.choice(idx, n)
            lam = rng.beta(0.4, 0.4, n)[:, None]
            mx.append(lam * Xtr[a] + (1 - lam) * Xtr[b])
            my.append(np.full(n, c))
        Xtr, ytr = np.vstack([Xtr] + mx), np.concatenate([ytr] + my)
        w = np.concatenate([w, np.full(len(ytr) - len(w), w.mean())])

    if cfg.get("stack"):
        assert not cfg.get("mixup") and not cfg.get("lab_w"), "stack is used alone"
        ls, lm = D.lab_model(kind)
        full = slice(None) if kind == "panns" else features.F68
        lab_p = lambda rows: lm.predict_proba(np.nan_to_num(ls.transform(B["X"][rows][:, full])))[:, 1][:, None]  # noqa: E731
        Xtr, Xte = np.hstack([Xtr, lab_p(m_tr)]), np.hstack([Xte, lab_p(m_te)])

    lab_w = cfg.get("lab_w", 0.0)
    if lab_w > 0:                              # lab rows with total weight = lab_w x field weight
        LX, Ly = D.lab_panns if kind == "panns" else D.lab_hand
        lw = compute_sample_weight("balanced", Ly)
        lw = lw / lw.sum() * w.sum() * lab_w
        Xtr, ytr, w = np.vstack([Xtr, LX[:, cols]]), np.concatenate([ytr, Ly]), np.concatenate([w, lw])

    s = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = np.nan_to_num(s.transform(Xtr)), np.nan_to_num(s.transform(Xte))
    if kind == "panns":
        m = LogisticRegression(C=cfg.get("C", 0.01), max_iter=3000).fit(Xtr_s, ytr, sample_weight=w)
    else:
        m = XGBClassifier(**XGB_PARAMS).fit(Xtr_s, ytr, sample_weight=w)
    return float(m.predict_proba(Xte_s)[:, 1].mean())


# --------------------------------------------------------------------------- LOSO and metrics
def loso(cfg: dict, seed: int = 0, n_jobs: int = -1) -> dict:
    names, _, is8 = field_data().sites()
    ev = [s for s in names if is8[s]] if cfg.get("scope") == "ONLY8092" else names
    scores = Parallel(n_jobs=n_jobs)(delayed(fold_score)(cfg, [t for t in ev if t != s], s, seed) for s in ev)
    return dict(zip(ev, scores))


def youden_threshold(sc, yy) -> float:
    if len(set(yy)) < 2:
        return 0.5
    f, t, th = roc_curve(yy, sc)
    j = t - f
    j[~np.isfinite(th)] = -np.inf
    return float(th[int(np.argmax(j))])


def site_metrics(site_scores: dict, n_boot: int = 2000) -> dict:
    """Site AUC, within-8092 AUC with exact permutation p and bootstrap CI, separation gap, Brier, correct counts."""
    _, y, is8 = field_data().sites()
    ev = list(site_scores)
    sc, yy = np.array([site_scores[s] for s in ev]), np.array([y[s] for s in ev])
    m8 = np.array([is8[s] for s in ev])
    out = dict(n_sites=len(ev), site_auc=roc_auc_score(yy, sc))
    s8, y8 = sc[m8], yy[m8]
    out["w8092_auc"] = roc_auc_score(y8, s8)
    out["w8092_p"] = metrics.exact_permutation_p(y8, s8)[0]
    rng = np.random.default_rng(0)
    L, N = s8[y8 == 1], s8[y8 == 0]
    boots = []
    for _ in range(n_boot):
        bl, bn = rng.choice(L, len(L))[:, None], rng.choice(N, len(N))[None, :]
        boots.append(np.mean(bl > bn) + 0.5 * np.mean(bl == bn))
    out["w8092_ci_lo"], out["w8092_ci_hi"] = np.percentile(boots, [2.5, 97.5])
    out["w8092_gap"] = float(L.min() - N.max())
    out["brier"] = float(np.mean((sc - yy) ** 2))
    thr = youden_threshold(sc, yy)
    out["correct_global"] = int(((sc >= thr) == yy).sum())
    out["correct_loso"] = int(sum((sc[i] >= youden_threshold(np.delete(sc, i), np.delete(yy, i))) == yy[i] for i in range(len(ev))))
    return out
