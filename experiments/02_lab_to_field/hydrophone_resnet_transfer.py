"""Table 5 (LeakNet hydrophone-branch rows): lab-trained hydrophone ResNet scored on the 18 field sites, GPU.

The LeakNet hydrophone branch (HydroCNN + binary head) is trained on the lab hydrophone spectrograms of
the 40 paired scenarios (data/processed/<file>.npy, 257 x 63 windows at 8 kHz) with a 15 % inner
validation split of scenarios for early stopping, then applied without any field label to the field
hydrophone recordings, resampled to 8 kHz and converted with the same STFT settings. Two heads:
the network output and an XGBoost head on the frozen 256-d features of all lab windows.

Note: the lab spectrograms in data/processed are inputs of this repository (see data/README.md); the
script that originally produced them is not part of the project archive.

Output: hydrophone_resnet_transfer.csv (site AUC with 95% CI, 8092 Hz AUC, mean window scores per class)
"""
import re

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from xgboost import XGBClassifier

from lab2field import data, linear, metrics, paths, splits
from lab2field.models import HydrophoneResNet
from lab2field.paths import result_path
from lab2field.runtime import SEED, require_cuda, seed_everything
from lab2field.spectra import field_hydrophone_specs_8k, minmax_per_window

DEV = require_cuda()


def scenario_of(path: str) -> str:
    return re.sub(r"_(?:N_|NN_)?(?:A|H|P)[12].*", "", re.sub(r"\.[^.]+$", "", path.replace("\\", "/").split("/")[-1]))


def sensor_number(stem: str) -> str:
    m = re.search(r"(?:A|H|P)([12])", stem)
    return m.group(1) if m else "1"


def lab_spectrograms():
    """Hydrophone spectrograms of the scenarios that have both a hydrophone and an accelerometer file."""
    df = pd.read_csv(paths.SPLIT_INFO)
    df["fname"] = df.file_path.map(lambda p: re.sub(r"\.[^.]+$", "", p.replace("\\", "/").split("/")[-1]))
    df["exp"] = df.file_path.map(scenario_of)
    df["snum"] = df.fname.map(sensor_number)
    specs, ys, exps = [], [], []
    for (exp, _), grp in df.groupby(["exp", "snum"]):
        hyd, acc = grp[grp.sensor_type == "hydrophone"], grp[grp.sensor_type == "accelerometer"]
        if hyd.empty or acc.empty:
            continue
        hf, af = paths.LAB_SPECTROGRAMS / f"{hyd.iloc[0].fname}.npy", paths.LAB_SPECTROGRAMS / f"{acc.iloc[0].fname}.npy"
        if not (hf.exists() and af.exists()):
            continue
        n = min(np.load(hf, mmap_mode="r").shape[0], np.load(af, mmap_mode="r").shape[0])
        specs.append(minmax_per_window(np.load(hf, mmap_mode="r")[:n]))
        ys.append(np.full(n, int(hyd.iloc[0].label), dtype=np.int64))
        exps += [exp] * n
    return np.concatenate(specs)[:, None], np.concatenate(ys), np.array(exps)


def train(X, y, exps):
    units = sorted(pd.unique(exps))
    label = {e: int(y[exps == e][0]) for e in units}
    tr_e, vl_e = splits.inner_validation_split(units, label)
    tr, vl = np.isin(exps, tr_e), np.isin(exps, vl_e)
    Xvl, yvl = torch.tensor(X[vl], dtype=torch.float32, device=DEV), torch.tensor(y[vl], dtype=torch.float32, device=DEV)
    c0, c1 = int((y[tr] == 0).sum()), int((y[tr] == 1).sum())
    sampler = WeightedRandomSampler([1.0 / c1 if v == 1 else 1.0 / c0 for v in y[tr]], int(tr.sum()), replacement=True)
    loader = DataLoader(TensorDataset(torch.tensor(X[tr], dtype=torch.float32), torch.tensor(y[tr], dtype=torch.float32)),
                        batch_size=64, sampler=sampler)
    torch.manual_seed(SEED)
    net = HydrophoneResNet().to(DEV)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([c0 / max(c1, 1)], device=DEV))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=15, T_mult=2)
    best, state, stall = float("inf"), None, 0
    for _ in range(50):
        net.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad()
            if torch.rand(1).item() < 0.5:                       # spectrogram noise augmentation
                xb = (xb + torch.randn_like(xb) * 0.04).clamp(0.0, 1.0)
            out, _ = net(xb)
            crit(out.squeeze(1), yb).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vl_loss = crit(net(Xvl)[0].squeeze(1), yvl).item()
        if vl_loss < best - 1e-4:
            best, state, stall = vl_loss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            stall += 1
        if stall >= 12:
            break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        val_auc = metrics.auc(y[vl], torch.sigmoid(net(Xvl)[0].squeeze(1)).cpu().numpy())
        F_lab = np.vstack([net(torch.tensor(X[i:i + 256], dtype=torch.float32, device=DEV))[1].cpu().numpy()
                           for i in range(0, len(X), 256)])
    return net, F_lab, val_auc


def main():
    seed_everything(SEED)
    X, y, exps = lab_spectrograms()
    net, F_lab, val_auc = train(X, y, exps)

    recs = data.hydrophone_recordings()
    raws = []
    for r in recs:
        raw, sr = sf.read(str(r.path))
        raws.append((raw[:, 0] if raw.ndim > 1 else raw, sr))
    S, counts = field_hydrophone_specs_8k(raws, DEV)
    site = np.repeat([r.group for r in recs], counts)
    yw = np.repeat([r.label for r in recs], counts)
    srw = np.repeat([sr for _, sr in raws], counts)
    with torch.no_grad():
        lg, F_field = net(S)
    heads = {"network output": torch.sigmoid(lg.squeeze(1)).cpu().numpy()}
    Xtr, Xte = (torch.as_tensor(a, dtype=torch.float32, device=DEV) for a in (F_lab, F_field.cpu().numpy()))
    mu, sd = linear.standardize_fit(Xtr)
    xgb = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        tree_method="hist", device="cuda", random_state=SEED, eval_metric="logloss", verbosity=0)
    xgb.fit(((Xtr - mu) / sd).cpu().numpy(), y, sample_weight=compute_sample_weight("balanced", y))
    heads["XGBoost head"] = xgb.predict_proba(((Xte - mu) / sd).cpu().numpy())[:, 1]

    rows, site_frames = [], []
    for name, p in heads.items():
        u = metrics.unit_scores(p, yw, site, extra={"sr": srw})
        site_frames.append(u.assign(model=name))
        lo, hi = metrics.bootstrap_ci(u.y, u.score)
        in8 = (u.sr == 8092).to_numpy()
        rows.append(dict(model=f"hydrophone ResNet, {name}", lab_inner_val_window_auc=val_auc,
                         field_window_auc=metrics.auc(yw, p), field_site_auc=metrics.auc(u.y, u.score), ci95_lo=lo, ci95_hi=hi,
                         auc_8092=metrics.auc(u.y[in8], u.score[in8]), mean_p_noleak=p[yw == 0].mean(), mean_p_leak=p[yw == 1].mean()))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(result_path("hydrophone_resnet_transfer.csv"), index=False)
    pd.concat(site_frames).to_csv(result_path("hydrophone_resnet_transfer_sites.csv"), index=False)  # enables 0.5-threshold metrics
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
