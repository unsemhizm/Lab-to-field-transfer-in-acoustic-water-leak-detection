"""Table 5 (common-band rows), Table D2 (ResNet rows), Figure 9: common-band 2-D ResNet, GPU.

Part 1  lab validation: 40-fold leave-one-scenario-out on the 40 lab scenarios; each fold trains a
        ResNet (early stopping on a 15 % inner validation split of scenarios) and scores the held-out
        scenario with (a) the network's own output and (b) an L2 logistic head on its 256-d features;
        PANNs + L2 logistic regression (C = 0.1) is scored on the same folds.
Part 2  zero-shot transfer: one ResNet trained on the lab training split, scored on the 18 hydrophone
        sites and the 30 noise-logger stations with three heads (own output, L2-LR, XGBoost).
Part 3  few-label adaptation on the 8092 Hz subset (1+1, 1+2, 2+2) with the Part-2 network:
        frozen + lab-only head, frozen + field-only head, frozen + LR-PRIOR; for 1+2 also full and
        last-block fine-tuning. The 1+1 / 2+2 fine-tuning rows come from fewshot_backbones.py
        (run it first), whose base network was trained separately; this is how the paper's table was built.

Outputs: common_band_resnet_loeo_transfer.csv, common_band_resnet_adaptation.csv
Runtime: ~25 min on an RTX 4050.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import expit
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from lab2field import caches, linear, metrics, splits
from lab2field.models import CommonBandResNet2D, batched_forward
from lab2field.paths import result_path
from lab2field.runtime import SEED, describe_gpu, require_cuda, seed_everything, timed
from lab2field.spectra import common_band_log_stft

DEV = require_cuda()
LR67 = linear.EXP67_SOLVER


def seed(s=SEED):
    seed_everything(s, cudnn_benchmark=False)


def row(phase, model, y, s, n_units, extra=None):
    pred = (s >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    lo, hi = metrics.bootstrap_ci(y, s)
    return dict(phase=phase, model=model, n_units=n_units, auc=roc_auc_score(y, s), ci95_lo=lo, ci95_hi=hi,
                acc_05=accuracy_score(y, pred), sens_05=tp / max(tp + fn, 1), spec_05=tn / max(tn + fp, 1), **(extra or {}))


# --------------------------------------------------------------------------- part 1
def lab_loeo(win, E, scaler):
    m40 = win.mask(domain="lab", kind="clean") & (win.meta.group != "Background Noise").to_numpy()
    meta = win.meta.loc[m40].reset_index(drop=True)
    S = common_band_log_stft(win.W[m40], DEV)
    E_t = torch.as_tensor(E[m40], dtype=torch.float32, device=DEV)
    y = meta.y.to_numpy(dtype=int)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=DEV)
    g = meta.group.to_numpy(dtype=str)
    scenarios = sorted(pd.unique(g))
    assert len(scenarios) == 40
    label = {e: int(y[g == e][0]) for e in scenarios}

    own, head, panns = [], [], []
    for fi, test in enumerate(scenarios):
        seed(SEED + fi)
        tr_s, vl_s = splits.inner_validation_split([e for e in scenarios if e != test], label)
        in_tr, in_vl, in_all, in_te = np.isin(g, tr_s), np.isin(g, vl_s), g != test, g == test
        p, *_ = linear.fit_predict_standardized(E_t[in_all], y_t[in_all], E_t[in_te], C=0.1, **LR67)
        panns.append(float(p.mean()))

        idx = {k: torch.as_tensor(np.where(m)[0], dtype=torch.long, device=DEV) for k, m in
               (("tr", in_tr), ("vl", in_vl), ("te", in_te), ("all", in_all))}
        n1 = y_t[idx["tr"]].sum().clamp_min(1.0)
        pos_w = torch.tensor([(len(idx["tr"]) - n1).clamp_min(1.0) / n1], device=DEV)
        net = CommonBandResNet2D().to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
        best, state, wait = float("inf"), None, 0
        for _ in range(20):
            net.train()
            perm = idx["tr"][torch.randperm(len(idx["tr"]), device=DEV)]
            for bi in range(0, (len(perm) // 128) * 128, 128):      # full batches of 128 only
                b = perm[bi:bi + 128]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    lg, _ = net(S[b])
                    loss = F.binary_cross_entropy_with_logits(lg, y_t[b], pos_weight=pos_w)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            vl_lg, _ = batched_forward(net, S[idx["vl"]], amp=True)
            vl_loss = F.binary_cross_entropy_with_logits(vl_lg, y_t[idx["vl"]], pos_weight=pos_w).item()
            if vl_loss < best - 1e-4:
                best, state, wait = vl_loss, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= 6:
                    break
        net.load_state_dict(state)
        te_lg, te_ft = batched_forward(net, S[idx["te"]], amp=True)
        own.append(float(torch.sigmoid(te_lg).mean().item()))
        _, tr_ft = batched_forward(net, S[idx["all"]], amp=True)
        p, *_ = linear.fit_predict_standardized(tr_ft, y_t[idx["all"]], te_ft, C=0.1, **LR67)
        head.append(float(p.mean()))
        if fi == 0 or (fi + 1) % 10 == 0:
            print(f"  LOEO fold {fi + 1}/40", flush=True)

    yl = np.array([label[e] for e in scenarios])
    return [row("lab LOEO, 40 scenarios", name, yl, np.array(s), 40) for name, s in
            (("ResNet own output", own), ("ResNet + L2-LR", head), ("PANNs + L2-LR", panns))]


# --------------------------------------------------------------------------- part 2
def zero_shot(win):
    seed(SEED)
    lab_tr, lab_vl = win.mask(domain="lab", kind="clean", split="train"), win.mask(domain="lab", kind="clean", split="val")
    hy, nl = win.mask(domain="hydro", kind="clean"), win.mask(domain="nl", kind="clean")
    S = {k: common_band_log_stft(win.W[m], DEV) for k, m in (("tr", lab_tr), ("vl", lab_vl), ("hy", hy), ("nl", nl))}
    y_tr = win.meta.y.to_numpy(dtype=int)[lab_tr]
    y_vl = win.meta.y.to_numpy(dtype=int)[lab_vl]
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.float32, device=DEV)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)], device=DEV)

    gen = torch.Generator()
    gen.manual_seed(SEED)
    loader = DataLoader(TensorDataset(S["tr"], y_tr_t), batch_size=64, shuffle=True, generator=gen)
    net = CommonBandResNet2D().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    best_auc, state = -1.0, None
    for _ in range(20):                      # model selection on lab validation AUC
        net.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            lg, _ = net(xb)
            F.binary_cross_entropy_with_logits(lg, yb, pos_weight=pos_w).backward()
            opt.step()
        vl_lg, _ = batched_forward(net, S["vl"], amp=True)
        vl_auc = roc_auc_score(y_vl, torch.sigmoid(vl_lg).cpu().numpy())
        if vl_auc > best_auc:
            best_auc, state = vl_auc, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    _, F_tr = batched_forward(net, S["tr"], amp=True)
    hy_lg, F_hy = batched_forward(net, S["hy"], amp=True)
    nl_lg, F_nl = batched_forward(net, S["nl"], amp=True)

    p_hy, w, b, mu, sd = linear.fit_predict_standardized(F_tr, y_tr_t, F_hy, C=0.01, **LR67)
    p_nl = linear.predict_logistic((F_nl - mu) / sd, w, b)
    xgb = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)), tree_method="hist",
                        device="cuda", random_state=SEED, eval_metric="logloss", verbosity=0)
    xgb.fit(F_tr.cpu().numpy(), y_tr)

    hm, nm = win.meta.loc[hy].reset_index(drop=True), win.meta.loc[nl].reset_index(drop=True)
    rows = []
    for name, ph, pn in (("ResNet own output", torch.sigmoid(hy_lg).cpu().numpy(), torch.sigmoid(nl_lg).cpu().numpy()),
                         ("ResNet + L2-LR (C=0.01)", p_hy, p_nl),
                         ("ResNet + XGBoost", xgb.predict_proba(F_hy.cpu().numpy())[:, 1], xgb.predict_proba(F_nl.cpu().numpy())[:, 1])):
        h = metrics.unit_scores(ph, hm.y, hm.group, extra={"sr": hm.sr})
        n = metrics.unit_scores(pn, nm.y, nm.group)
        in8 = (h.sr == 8092).to_numpy()
        rows.append(row(f"zero-shot field transfer (lab val AUC {best_auc:.3f})", name, h.y.to_numpy(), h.score.to_numpy(), 18,
                        dict(auc_8092=metrics.auc(h.y[in8], h.score[in8]), device_auc=metrics.auc(in8.astype(int), h.score),
                             noise_logger_auc=metrics.auc(n.y, n.score))))
    base = dict(state=state, F_hy=F_hy, mu=mu, sd=sd, w=w.cpu().numpy(), b=b, S_hy=S["hy"], meta=hm)
    return rows, base


# --------------------------------------------------------------------------- part 3
def adaptation(base, scaler, finetune_rows_path):
    hm = base["meta"]
    m8 = (hm.sr == 8092).to_numpy()
    S8, F8_t = base["S_hy"][m8], base["F_hy"][m8]
    F8_lsc = (F8_t.cpu().numpy() - base["mu"].cpu().numpy()) / base["sd"].cpu().numpy()
    sites, y = hm.group.to_numpy(dtype=str)[m8], hm.y.to_numpy(dtype=int)[m8]
    y_t = torch.as_tensor(y, dtype=torch.float32, device=DEV)
    pos, neg = sorted(set(sites[y == 1])), sorted(set(sites[y == 0]))
    previous = pd.read_csv(finetune_rows_path)

    rows = []
    for setting, kp, kn in (("1+1", 1, 1), ("1+2", 1, 2), ("2+2", 2, 2)):
        combos = splits.few_label_splits(pos, neg, kp, kn)
        finetune_here = setting == "1+2"
        res = {k: [] for k in ("frozen + lab head (zero-shot)", "frozen + field-only head", "frozen + LR-PRIOR (lambda=0.1)")}
        if finetune_here:
            res.update({"full fine-tuning": [], "last-block fine-tuning": []})
        for p_tr, n_tr in combos:
            in_tr = np.isin(sites, list(set(p_tr) | set(n_tr)))
            in_te = ~in_tr

            def score(p):
                u = metrics.unit_scores(p, y[in_te], sites[in_te])
                return roc_auc_score(u.y, u.score), accuracy_score(u.y, (u.score >= 0.5).astype(int))

            res["frozen + lab head (zero-shot)"].append(score(expit(F8_lsc[in_te] @ base["w"] + base["b"])))
            p, *_ = linear.fit_predict_standardized(F8_t[in_tr], y_t[in_tr], F8_t[in_te], C=0.1, **LR67)
            res["frozen + field-only head"].append(score(p))
            wp, bp = linear.fit_lr_prior_lbfgsb(F8_lsc[in_tr], y[in_tr], base["w"], base["b"], lam=0.1)
            res["frozen + LR-PRIOR (lambda=0.1)"].append(score(expit(F8_lsc[in_te] @ wp + bp)))
            if finetune_here:
                y_sub = y_t[in_tr]
                pw = torch.tensor([(len(y_sub) - y_sub.sum()) / y_sub.sum().clamp_min(1.0)], device=DEV)
                for name, freeze_early in (("full fine-tuning", False), ("last-block fine-tuning", True)):
                    seed(SEED)
                    net = CommonBandResNet2D().to(DEV)
                    net.load_state_dict(base["state"])
                    if freeze_early:
                        for prm in net.stem_and_early.parameters():
                            prm.requires_grad = False
                    opt = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], lr=1e-4, weight_decay=1e-4)
                    net.train()
                    if freeze_early:
                        net.stem_and_early.eval()
                    for _ in range(25):                       # 25 full-batch steps
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda"):
                            lg, _ = net(S8[in_tr])
                            loss = F.binary_cross_entropy_with_logits(lg, y_sub, pos_weight=pw)
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()
                    lg_te, _ = batched_forward(net, S8[in_te], amp=True)
                    res[name].append(score(torch.sigmoid(lg_te).cpu().numpy()))
        if not finetune_here:
            # all common-band rows of fewshot_backbones.py for this setting, as in the paper's table
            prev = previous[previous.backbone.str.startswith("common-band") & (previous.setting == setting)]
            rows.extend(prev.assign(backbone="common-band ResNet (256-d)").to_dict("records"))
        for method, vals in res.items():
            rows.append(dict(backbone="common-band ResNet (256-d)", setting=setting, method=method,
                             **metrics.summarize_splits([v[0] for v in vals], [v[1] for v in vals])))
        print(f"  adaptation {setting} done", flush=True)
    return rows


def main():
    print(describe_gpu())
    seed(SEED)
    win = caches.load_windows()
    E = caches.load_panns()
    scaler = torch.amp.GradScaler("cuda")
    with timed("part 1: lab LOEO"):
        rows = lab_loeo(win, E, scaler)
    with timed("part 2: zero-shot transfer"):
        r2, base = zero_shot(win)
        rows += r2
    pd.DataFrame(rows).round(4).to_csv(result_path("common_band_resnet_loeo_transfer.csv"), index=False)
    with timed("part 3: adaptation"):
        adapt = adaptation(base, scaler, result_path("fewshot_backbones.csv"))
    panns_rows = pd.read_csv(result_path("fewshot_backbones.csv"))
    panns_rows = panns_rows[panns_rows.backbone.str.startswith("PANNs")]
    pd.concat([pd.DataFrame(adapt), panns_rows], ignore_index=True).round(4).to_csv(
        result_path("common_band_resnet_adaptation.csv"), index=False)


if __name__ == "__main__":
    main()
