"""Table D2, Figure 9: few-label adaptation on the 8092 Hz subset with two backbones, GPU.

8092 Hz hydrophone subset: 3 leak and 8 no-leak sites. Every choice of k leak + m no-leak training
sites is evaluated (1+1: 24 splits, 1+2 and 2+2: 84 splits); the remaining sites are the test set.

PANNs CNN14 (frozen 2048-d, windows from the field bank), methods:
  lab-only linear (zero-shot) | lab-pretrained MLP adapter, fine-tuned on the field split |
  field-only MLP | field-only linear | LR-PRIOR (lambda = 0.1)
Common-band ResNet (trained here on the lab training split, model selection on lab validation AUC):
  frozen + lab head (zero-shot) | full fine-tuning | last-block fine-tuning | frozen + LR-PRIOR

Output: fewshot_backbones.csv (mean / SD / median / min AUC and mean accuracy at 0.5 over splits)
Runtime: ~30 min on an RTX 4050.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from lab2field import caches, linear, metrics, splits
from lab2field.models import CommonBandResNet2D, MLPAdapter
from lab2field.paths import result_path
from lab2field.runtime import SEED, describe_gpu, require_cuda, seed_everything, timed
from lab2field.spectra import common_band_log_stft

DEV = require_cuda()
SETTINGS_PANNS = (("1+1", 1, 1), ("1+2", 1, 2), ("2+2", 2, 2))
SETTINGS_RESNET = (("1+1", 1, 1), ("2+2", 2, 2))


def site_scorer(sites_te, y_te):
    def score(p):
        u = metrics.unit_scores(p, y_te, sites_te)
        return roc_auc_score(u.y, u.score), accuracy_score(u.y, (u.score >= 0.5).astype(int))
    return score


def summary_rows(backbone, setting, results):
    return [dict(backbone=backbone, setting=setting, method=m,
                 **metrics.summarize_splits([v[0] for v in vals], [v[1] for v in vals])) for m, vals in results.items()]


def train_mlp(net, X, y, pos_weight, lr, wd, steps):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    net.train()
    for _ in range(steps):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(net(X), y, pos_weight=pos_weight).backward()
        opt.step()
    net.eval()
    return net


def main():
    print(describe_gpu())
    seed_everything(SEED)
    win = caches.load_windows()
    E = caches.load_panns()
    meta = win.meta
    lab_tr, lab_vl = win.mask(domain="lab", kind="clean", split="train"), win.mask(domain="lab", kind="clean", split="val")

    Xf, _, yf, sf, srf = caches.load_field_bank().clean("panns")
    m8 = srf == 8092
    X8, y8, s8 = torch.as_tensor(Xf[m8], dtype=torch.float32, device=DEV), yf[m8], sf[m8]
    pos, neg = sorted(set(s8[y8 == 1])), sorted(set(s8[y8 == 0]))

    # ---------------------------------------------------------------- PANNs
    X_lab = torch.as_tensor(E[lab_tr], dtype=torch.float32, device=DEV)
    y_lab = torch.as_tensor(meta.y.to_numpy(dtype=np.float32)[lab_tr], device=DEV)
    mu_p, sd_p = linear.standardize_fit(X_lab)
    X_lab_s = (X_lab - mu_p) / sd_p
    w_lab, b_lab = linear.fit_logistic(X_lab_s, y_lab, C=0.01)
    lab_prior = linear.PannsLabPrior(E[lab_tr], y_lab)               # LR-PRIOR as in experiments 61-63

    torch.manual_seed(SEED)
    lab_mlp = MLPAdapter().to(DEV)                                     # lab pre-training of the adapter
    pos_w_lab = torch.tensor([(len(y_lab) - y_lab.sum()) / y_lab.sum()], device=DEV)
    opt = torch.optim.AdamW(lab_mlp.parameters(), lr=3e-4, weight_decay=1e-3)
    loader = DataLoader(TensorDataset(X_lab_s, y_lab), batch_size=128, shuffle=True)
    lab_mlp.train()
    for _ in range(20):
        for xb, yb in loader:
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(lab_mlp(xb), yb, pos_weight=pos_w_lab).backward()
            opt.step()
    lab_mlp_state = {k: v.detach().clone() for k, v in lab_mlp.state_dict().items()}

    rows = []
    with timed("PANNs adaptation"):
        for setting, kp, kn in SETTINGS_PANNS:
            res = {k: [] for k in ("lab-only linear (zero-shot)", "MLP adapter (lab pre-training + field fine-tuning)",
                                   "field-only MLP", "field-only linear", "LR-PRIOR (lambda=0.1)")}
            for p_tr, n_tr in splits.few_label_splits(pos, neg, kp, kn):
                in_tr = np.isin(s8, list(set(p_tr) | set(n_tr)))
                score = site_scorer(s8[~in_tr], y8[~in_tr])
                Xtr, Xte = X8[in_tr], X8[~in_tr]
                ytr = torch.as_tensor(y8[in_tr], dtype=torch.float32, device=DEV)
                Xtr_l, Xte_l = (Xtr - mu_p) / sd_p, (Xte - mu_p) / sd_p
                mu_f, sd_f = linear.standardize_fit(Xtr)
                Xtr_f, Xte_f = (Xtr - mu_f) / sd_f, (Xte - mu_f) / sd_f

                res["lab-only linear (zero-shot)"].append(score(linear.predict_logistic(Xte_l, w_lab, b_lab)))
                res["LR-PRIOR (lambda=0.1)"].append(score(lab_prior.fit_predict(Xtr, ytr, Xte, lam=0.1)))
                w, b = linear.fit_logistic(Xtr_f, ytr, C=0.1)
                res["field-only linear"].append(score(linear.predict_logistic(Xte_f, w, b)))

                pw = torch.tensor([(len(ytr) - ytr.sum()) / ytr.sum().clamp_min(1.0)], device=DEV)
                torch.manual_seed(SEED)
                net = MLPAdapter().to(DEV)
                net.load_state_dict(lab_mlp_state)
                net = train_mlp(net, Xtr_l, ytr, pw, lr=5e-4, wd=1e-4, steps=30)
                with torch.no_grad():
                    res["MLP adapter (lab pre-training + field fine-tuning)"].append(score(torch.sigmoid(net(Xte_l)).cpu().numpy()))
                torch.manual_seed(SEED)
                net = train_mlp(MLPAdapter().to(DEV), Xtr_f, ytr, pw, lr=1e-3, wd=1e-4, steps=30)
                with torch.no_grad():
                    res["field-only MLP"].append(score(torch.sigmoid(net(Xte_f)).cpu().numpy()))
            rows += summary_rows("PANNs CNN14 (2048-d)", setting, res)

    # ---------------------------------------------------------------- common-band ResNet
    f8 = win.mask(domain="hydro", kind="clean", sr=8092)
    S_tr, S_vl, S8 = (common_band_log_stft(win.W[m], DEV) for m in (lab_tr, lab_vl, f8))
    y_vl = meta.y.to_numpy(dtype=int)[lab_vl]
    m8meta = meta.loc[f8].reset_index(drop=True)
    s8c, y8c = m8meta.group.to_numpy(dtype=str), m8meta.y.to_numpy(dtype=int)

    with timed("ResNet pre-training"):
        torch.manual_seed(SEED)
        base = CommonBandResNet2D().to(DEV)
        opt = torch.optim.AdamW(base.parameters(), lr=3e-4, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(S_tr, y_lab), batch_size=64, shuffle=True)
        best_auc, best_state = -1.0, None
        for _ in range(20):
            base.train()
            for xb, yb in loader:
                opt.zero_grad()
                lg, _ = base(xb)
                F.binary_cross_entropy_with_logits(lg, yb, pos_weight=pos_w_lab).backward()
                opt.step()
            vl_auc = roc_auc_score(y_vl, torch.sigmoid(_forward(base, S_vl)[0]).cpu().numpy())
            if vl_auc > best_auc:
                best_auc, best_state = vl_auc, {k: v.detach().clone() for k, v in base.state_dict().items()}
        base.load_state_dict(best_state)
        _, F_lab = _forward(base, S_tr)
        _, F8 = _forward(base, S8)
        base.eval()
        with torch.no_grad():
            H8 = torch.cat([base.stem_and_early(S8[i:i + 128]) for i in range(0, len(S8), 128)])
        mu_c, sd_c = linear.standardize_fit(F_lab)
        w_c, b_c = linear.fit_logistic((F_lab - mu_c) / sd_c, y_lab, C=0.01)

    with timed("ResNet adaptation"):
        for setting, kp, kn in SETTINGS_RESNET:
            res = {k: [] for k in ("frozen + lab head (zero-shot)", "full fine-tuning", "last-block fine-tuning",
                                   "frozen + LR-PRIOR (lambda=0.1)")}
            for p_tr, n_tr in splits.few_label_splits(pos, neg, kp, kn):
                in_tr = np.isin(s8c, list(set(p_tr) | set(n_tr)))
                score = site_scorer(s8c[~in_tr], y8c[~in_tr])
                ytr = torch.as_tensor(y8c[in_tr], dtype=torch.float32, device=DEV)
                pw = torch.tensor([(len(ytr) - ytr.sum()) / ytr.sum().clamp_min(1.0)], device=DEV)
                Ftr, Fte = (F8[in_tr] - mu_c) / sd_c, (F8[~in_tr] - mu_c) / sd_c
                res["frozen + lab head (zero-shot)"].append(score(linear.predict_logistic(Fte, w_c, b_c)))
                w, b = linear.fit_logistic(Ftr, ytr, prior=(w_c, b_c, 0.1))
                res["frozen + LR-PRIOR (lambda=0.1)"].append(score(linear.predict_logistic(Fte, w, b)))

                torch.manual_seed(SEED)                                    # full fine-tuning, mini-batches of 64
                net = CommonBandResNet2D().to(DEV)
                net.load_state_dict(best_state)
                opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
                S_sub = S8[in_tr]
                net.train()
                for _ in range(12):
                    for bi in range(0, len(S_sub), 64):
                        opt.zero_grad()
                        lg, _ = net(S_sub[bi:bi + 64])
                        F.binary_cross_entropy_with_logits(lg, ytr[bi:bi + 64], pos_weight=pw).backward()
                        opt.step()
                res["full fine-tuning"].append(score(torch.sigmoid(_forward(net, S8[~in_tr], bs=128)[0]).cpu().numpy()))

                torch.manual_seed(SEED)                                    # last block on cached early activations
                net = CommonBandResNet2D().to(DEV)
                net.load_state_dict(best_state)
                opt = torch.optim.AdamW(list(net.top_block.parameters()) + list(net.proj.parameters()) + list(net.cls.parameters()),
                                        lr=1e-4, weight_decay=1e-4)
                net.train()
                for _ in range(12):
                    opt.zero_grad()
                    F.binary_cross_entropy_with_logits(net.head_from_early(H8[in_tr]), ytr, pos_weight=pw).backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    res["last-block fine-tuning"].append(score(torch.sigmoid(net.head_from_early(H8[~in_tr])).cpu().numpy()))
            rows += summary_rows(f"common-band ResNet (lab val AUC {best_auc:.3f})", setting, res)

    pd.DataFrame(rows).round(4).to_csv(result_path("fewshot_backbones.csv"), index=False)


def _forward(net, S, bs=128):
    """Evaluation-mode forward pass without mixed precision (as in the original control script)."""
    net.eval()
    lg, ft = [], []
    with torch.no_grad():
        for i in range(0, len(S), bs):
            a, b = net(S[i:i + bs])
            lg.append(a)
            ft.append(b)
    return torch.cat(lg), torch.cat(ft)


if __name__ == "__main__":
    main()
