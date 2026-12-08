"""LEGACY (vendored as run for the paper): LeakNet lab LOEO, two-branch CNN + ML ensemble.

Repository changes, all mechanical: paths come from lab2field.paths, the GPU is required, and the
per-scenario output is written to results/runs/leaknet_loeo_run<N>.csv (``--repeat N``). The training
code is unchanged; it is not seeded per fold, so repeats differ (the paper reports repeats 1 and 2).
Input: data/processed/<file>.npy lab spectrograms and accelerometer windows (see data/README.md).

cnn_ml_lab_classifier.py  --  hybrid CNN + ML water-leak detection
                               v3 -- LOEO (Leave-One-Experiment-Out)

Evaluation: LOEO cross-validation
  - each of the 41 experiments is held out in turn as the TEST experiment
  - the model is trained on the remaining 40 experiments
  - result: 41 independent predictions -> honest accuracy
  - unlike a fixed 9-sample test set, this is statistically meaningful

Architecture:
  Feature extractor : HydrophoneCNN (2D) + AccelerometerCNN (1D) -> 512-dim
  Classifier        : XGBoost + RandomForest + SVM soft-voting ensemble

Run:
  .venv/Scripts/python cnn_ml_lab_classifier.py
  Expected runtime: ~60-90 min (41 folds x ~2 min CNN training)
"""

import os, re, uuid, warnings, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)
from xgboost import XGBClassifier
import joblib

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

# ------------------------------------------------------------------ CONFIG
from lab2field import paths as _paths
from lab2field.runtime import require_cuda as _require_cuda
PROCESSED_DIR = str(_paths.LAB_SPECTROGRAMS)
SPLIT_INFO    = str(_paths.SPLIT_INFO)
RESULTS_DIR   = str(_paths.RESULTS_DIR / "legacy")
FIGURES_DIR   = os.path.join(RESULTS_DIR, "figures")
LOG_FILE      = os.path.join(RESULTS_DIR, "leaknet_runs_log.csv")

CNN_EPOCHS  = 50
CNN_LR      = 2e-4
CNN_BATCH   = 32
FEAT_DIM    = 256
DROPOUT     = 0.35
PATIENCE    = 12
VAL_RATIO   = 0.15

DEVICE = _require_cuda()
os.makedirs(FIGURES_DIR, exist_ok=True)
print(f"[device] {DEVICE}")


# ------------------------------------------------------------------ DATA

def parse_exp(fpath):
    fname = os.path.splitext(os.path.basename(fpath))[0]
    return re.sub(r"_(?:N_|NN_)?(?:A|H|P)[12].*", "", fname)

def sensor_num(fname):
    m = re.search(r"(?:A|H|P)([12])", fname)
    return m.group(1) if m else "1"

def load_experiment_table():
    df = pd.read_csv(SPLIT_INFO)
    df["exp"] = df["file_path"].apply(parse_exp)
    return df[["exp","label"]].drop_duplicates("exp").reset_index(drop=True)


class LabDataset(Dataset):
    def __init__(self, exp_list, augment=False):
        self.augment = augment
        self.samples = []
        df = pd.read_csv(SPLIT_INFO)
        df["fname"] = df["file_path"].apply(lambda p: os.path.splitext(os.path.basename(p))[0])
        df["exp"]  = df["file_path"].apply(parse_exp)
        df["snum"] = df["fname"].apply(sensor_num)
        df = df[df["exp"].isin(exp_list)].reset_index(drop=True)
        for (exp, snum), grp in df.groupby(["exp","snum"]):
            hydros = grp[grp["sensor_type"] == "hydrophone"]
            accels = grp[grp["sensor_type"] == "accelerometer"]
            if hydros.empty or accels.empty:
                continue
            hf = os.path.join(PROCESSED_DIR, f"{hydros.iloc[0]['fname']}.npy")
            af = os.path.join(PROCESSED_DIR, f"{accels.iloc[0]['fname']}.npy")
            if not (os.path.exists(hf) and os.path.exists(af)):
                continue
            try:
                n   = min(np.load(hf, mmap_mode="r").shape[0],
                          np.load(af, mmap_mode="r").shape[0])
                lbl = int(hydros.iloc[0]["label"])
                for w in range(n):
                    self.samples.append((hf, af, w, lbl, exp))
            except Exception:
                continue

    def __len__(self): return len(self.samples)

    def _hydro(self, path, w):
        raw = np.array(np.load(path, mmap_mode="r")[w], dtype=np.float32)
        mn, mx = raw.min(), raw.max()
        if mx - mn > 1e-8: raw = (raw - mn) / (mx - mn)
        t = torch.from_numpy(raw).unsqueeze(0)
        if self.augment:
            if torch.rand(1) < 0.5:
                t = torch.clamp(t + torch.randn_like(t)*0.02, 0., 1.)
            if torch.rand(1) < 0.4:
                f0 = torch.randint(0, 220, (1,)).item()
                t[:, f0:min(f0+torch.randint(5,25,(1,)).item(), 257), :] = 0.
            if torch.rand(1) < 0.3:
                t0 = torch.randint(0, 50, (1,)).item()
                t[:, :, t0:min(t0+torch.randint(3,15,(1,)).item(), 63)] = 0.
        return t

    def _accel(self, path, w):
        raw = np.array(np.load(path, mmap_mode="r")[w], dtype=np.float32)
        s = raw.std()
        if s > 1e-8: raw = (raw - raw.mean()) / s
        t = torch.from_numpy(raw)
        if self.augment and torch.rand(1) < 0.5:
            t = t + torch.randn_like(t) * 0.05
        return t

    def __getitem__(self, idx):
        hf, af, w, lbl, exp = self.samples[idx]
        return self._hydro(hf, w), self._accel(af, w), \
               torch.tensor(lbl, dtype=torch.float32), exp


def collate(batch):
    s, a, l, e = zip(*batch)
    return torch.stack(s), torch.stack(a), torch.stack(l), list(e)

def weighted_loader(ds, bs):
    lbls = [s[3] for s in ds.samples]
    cnt  = {0: lbls.count(0), 1: lbls.count(1)}
    w    = [1./(cnt[l]+1e-9) for l in lbls]
    samp = WeightedRandomSampler(w, len(w), replacement=True)
    return DataLoader(ds, bs, sampler=samp, num_workers=0, collate_fn=collate)

def plain_loader(ds, bs):
    return DataLoader(ds, bs, shuffle=False, num_workers=0, collate_fn=collate)


# ------------------------------------------------------------------ CNN

class Res2D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch,ch,3,padding=1,bias=False), nn.BatchNorm2d(ch), nn.GELU(),
            nn.Conv2d(ch,ch,3,padding=1,bias=False), nn.BatchNorm2d(ch))
        self.act = nn.GELU()
    def forward(self, x): return self.act(x + self.net(x))

class Res1D(nn.Module):
    def __init__(self, ch, k=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch,ch,k,padding=k//2,bias=False), nn.BatchNorm1d(ch), nn.GELU(),
            nn.Conv1d(ch,ch,k,padding=k//2,bias=False), nn.BatchNorm1d(ch))
        self.act = nn.GELU()
    def forward(self, x): return self.act(x + self.net(x))

class HydroCNN(nn.Module):
    def __init__(self, d=FEAT_DIM, drop=DROPOUT):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1,bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32,32,3,padding=1,bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1,bias=False), nn.BatchNorm2d(64), nn.GELU(),
            Res2D(64), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1,bias=False), nn.BatchNorm2d(128), nn.GELU(),
            Res2D(128), nn.MaxPool2d(2),
            nn.Conv2d(128,256,3,padding=1,bias=False), nn.BatchNorm2d(256), nn.GELU(),
            Res2D(256), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop),
                                  nn.Linear(256, d), nn.GELU())
    def forward(self, x): return self.head(self.enc(x))

class AccelCNN(nn.Module):
    def __init__(self, d=FEAT_DIM, drop=DROPOUT):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1,32,7,padding=3,bias=False), nn.BatchNorm1d(32), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32,64,5,padding=2,bias=False), nn.BatchNorm1d(64), nn.GELU(),
            Res1D(64,5), nn.MaxPool1d(2),
            nn.Conv1d(64,128,3,padding=1,bias=False), nn.BatchNorm1d(128), nn.GELU(),
            Res1D(128), nn.MaxPool1d(2),
            nn.Conv1d(128,256,3,padding=1,bias=False), nn.BatchNorm1d(256), nn.GELU(),
            Res1D(256), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop),
                                  nn.Linear(256, d), nn.GELU())
    def forward(self, x): return self.head(self.enc(x.unsqueeze(1)))

class LeakNet(nn.Module):
    def __init__(self, d=FEAT_DIM, drop=DROPOUT):
        super().__init__()
        self.hcnn = HydroCNN(d, drop)
        self.acnn = AccelCNN(d, drop)
        self.norm = nn.LayerNorm(d*2)
        self.clf  = nn.Sequential(
            nn.Linear(d*2, 256), nn.GELU(), nn.Dropout(drop*0.5),
            nn.Linear(256, 64),  nn.GELU(),
            nn.Linear(64, 1))
    def forward(self, spec, ts):
        f = self.norm(torch.cat([self.hcnn(spec), self.acnn(ts)], dim=1))
        return self.clf(f), f


# ------------------------------------------------------------------ CNN TRAIN

def train_cnn(model, tr_ldr, vl_ldr):
    lbls  = [s[3] for s in tr_ldr.dataset.samples]
    n0,n1 = lbls.count(0), lbls.count(1)
    pw    = n0/n1 if n1>0 else 1.
    crit  = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw]).to(DEVICE))
    opt   = optim.AdamW(model.parameters(), lr=CNN_LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=15, T_mult=2)
    best_loss, best_w, no_imp = float("inf"), None, 0
    for ep in range(1, CNN_EPOCHS+1):
        model.train()
        for s,a,l,_ in tr_ldr:
            s,a,l = s.to(DEVICE), a.to(DEVICE), l.to(DEVICE).unsqueeze(1)
            opt.zero_grad()
            out,_ = model(s,a)
            loss = crit(out,l)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        sched.step()
        model.eval(); vl = 0.
        with torch.no_grad():
            for s,a,l,_ in vl_ldr:
                s,a,l = s.to(DEVICE),a.to(DEVICE),l.to(DEVICE).unsqueeze(1)
                out,_ = model(s,a); vl += crit(out,l).item()
        vl /= max(len(vl_ldr),1)
        if vl < best_loss - 1e-4:
            best_loss = vl
            best_w = {k:v.clone() for k,v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= PATIENCE:
            break
    model.load_state_dict(best_w)
    return model


# ------------------------------------------------------------------ FEATURES

def extract(model, ldr):
    model.eval()
    feats, lbls, exps = [], [], []
    with torch.no_grad():
        for s,a,l,e in ldr:
            _,f = model(s.to(DEVICE), a.to(DEVICE))
            feats.append(f.cpu().numpy())
            lbls.append(l.numpy())
            exps.extend(e)
    return np.vstack(feats), np.concatenate(lbls), np.array(exps)


# ------------------------------------------------------------------ ML

def train_ml(X, y, scaler):
    n0,n1 = (y==0).sum(),(y==1).sum()
    spw   = n0/n1 if n1>0 else 1.
    xgb = XGBClassifier(
        n_estimators=600, max_depth=6, learning_rate=0.03,
        subsample=0.85, colsample_bytree=0.85,
        scale_pos_weight=spw, random_state=42,
        eval_metric="logloss", verbosity=0, tree_method="hist")
    rf = RandomForestClassifier(
        n_estimators=400, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1)
    svm = SVC(C=8., kernel="rbf", gamma="scale",
              class_weight="balanced", probability=True, random_state=42)
    xgb.fit(X, y.astype(int))
    rf.fit(X,  y.astype(int))
    svm.fit(scaler.transform(X), y.astype(int))
    return xgb, rf, svm

def proba(xgb, rf, svm, scaler, X):
    return (0.50 * xgb.predict_proba(X)[:,1]
          + 0.30 * rf.predict_proba(X)[:,1]
          + 0.20 * svm.predict_proba(scaler.transform(X))[:,1])


# ------------------------------------------------------------------ AGGREGATION

TOPK_FRAC = 0.20

def aggregate(p, method):
    """Reduce window probabilities to one score per experiment."""
    p = np.asarray(p)
    if method == "mean":
        return float(p.mean())
    if method == "topk":
        k = max(1, int(np.ceil(len(p) * TOPK_FRAC)))
        return float(np.sort(p)[-k:].mean())
    if method == "vote":
        return float((p >= 0.5).mean())
    raise ValueError(method)

def pick_threshold(scores, labels):
    """Threshold that maximises balanced accuracy on the inner-validation experiments only.
    Ties go to the threshold closest to 0.5. The test experiment is never used."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    best_t, best_s = 0.5, -1.
    for t in np.linspace(0.05, 0.95, 91):
        pred = (scores >= t).astype(int)
        tpr = ((pred == 1) & (labels == 1)).sum() / max((labels == 1).sum(), 1)
        tnr = ((pred == 0) & (labels == 0)).sum() / max((labels == 0).sum(), 1)
        s = (tpr + tnr) / 2
        if s > best_s + 1e-9 or (abs(s - best_s) <= 1e-9 and abs(t-0.5) < abs(best_t-0.5)):
            best_s, best_t = s, t
    return float(best_t)


# ------------------------------------------------------------------ VAL SPLIT

def inner_val_split(train_exps, exp_labels, ratio=VAL_RATIO, seed=42):
    rng = np.random.default_rng(seed)
    c0 = [e for e in train_exps if exp_labels[e]==0]
    c1 = [e for e in train_exps if exp_labels[e]==1]
    rng.shuffle(c0); rng.shuffle(c1)
    n0 = max(1, round(len(c0)*ratio))
    n1 = max(1, round(len(c1)*ratio))
    return c0[n0:] + c1[n1:], c0[:n0] + c1[:n1]


# ------------------------------------------------------------------ MAIN

def main():
    run_id = str(uuid.uuid4())[:8]
    t0 = time.time()

    print(f"\n{'='*62}")
    print(f"  CNN + ML v3  |  LOEO Cross-Validation  |  {run_id}")
    print(f"  41 independent predictions -> honest accuracy")
    print(f"{'='*62}")

    exp_df  = load_experiment_table()
    all_exp = exp_df["exp"].tolist()
    exp_lbl = dict(zip(exp_df["exp"], exp_df["label"]))
    print(f"\n  Total: {len(all_exp)} experiments  "
          f"(no-leak={sum(v==0 for v in exp_lbl.values())}  "
          f"leak={sum(v==1 for v in exp_lbl.values())})")

    results = []

    print(f"\n  {'No':<4} {'Test experiment':<26} {'G':<3} {'P':<3} "
          f"{'Prob':>6}  {'Status':<10}  {'s':>4}")
    print(f"  {'-'*65}")

    for i, test_exp in enumerate(all_exp):
        ft = time.time()
        train_all = [e for e in all_exp if e != test_exp]
        tr_exps, vl_exps = inner_val_split(train_all, exp_lbl)

        tr_ds = LabDataset(tr_exps, augment=True)
        vl_ds = LabDataset(vl_exps, augment=False)
        te_ds = LabDataset([test_exp], augment=False)

        if not tr_ds.samples or not vl_ds.samples or not te_ds.samples:
            print(f"  {i+1:<4} {test_exp:<26} SKIPPED")
            continue

        # train the CNN (validation split only for early stopping)
        model = LeakNet(FEAT_DIM, DROPOUT).to(DEVICE)
        model = train_cnn(model, weighted_loader(tr_ds, CNN_BATCH),
                                 plain_loader(vl_ds, CNN_BATCH))

        # extract features
        tr_full = LabDataset(train_all, augment=False)
        X_tr, y_tr, e_tr = extract(model, plain_loader(tr_full, CNN_BATCH))
        X_te, y_te, _ = extract(model, plain_loader(te_ds, CNN_BATCH))

        # scaler + ML ensemble on all training experiments; the test experiment is never seen
        sc = StandardScaler().fit(X_tr)
        xgb, rf, svm = train_ml(X_tr, y_tr, sc)

        # recording-level prediction (default: mean over all windows, threshold 0.5)
        p_te  = proba(xgb, rf, svm, sc, X_te)
        avg_p = aggregate(p_te, "mean")
        topk_p = aggregate(p_te, "topk")
        vote_p = aggregate(p_te, "vote")
        pred  = 1 if avg_p >= 0.5 else 0
        true  = int(exp_lbl[test_exp])
        ok    = pred == true

        # leakage-free threshold: ML trained on tr_exps only, threshold chosen on vl_exps
        tr_mask = np.isin(e_tr, tr_exps)
        sc_v = StandardScaler().fit(X_tr[tr_mask])
        xgb_v, rf_v, svm_v = train_ml(X_tr[tr_mask], y_tr[tr_mask], sc_v)
        v_scores, v_labels = [], []
        for ve in vl_exps:
            vm = e_tr == ve
            if vm.any():
                v_scores.append(aggregate(proba(xgb_v, rf_v, svm_v, sc_v, X_tr[vm]), "mean"))
                v_labels.append(int(exp_lbl[ve]))
        thr = pick_threshold(v_scores, v_labels) if len(set(v_labels)) > 1 else 0.5
        pred_vt = 1 if avg_p >= thr else 0

        elapsed = time.time() - ft
        print(f"  {i+1:<4} {test_exp:<26} {true:<3} {pred:<3} "
              f"{avg_p:>6.3f}  {'OK' if ok else '*** WRONG':<10}  {elapsed:>4.0f}s"
              f"  topk={topk_p:.3f} vote={vote_p:.3f} thr_val={thr:.2f}")

        results.append({"exp":test_exp,"true":true,"pred":pred,
                        "prob":avg_p,"n_win":len(te_ds),"correct":ok,
                        "prob_topk":topk_p,"prob_vote":vote_p,
                        "thr_val":thr,"pred_valthr":pred_vt})

    # ---- results
    df   = pd.DataFrame(results)
    acc  = df["correct"].mean()
    yt   = df["true"].values
    yp   = df["pred"].values
    ypr  = df["prob"].values
    prec = precision_score(yt, yp, zero_division=0)
    rec  = recall_score(yt,  yp, zero_division=0)
    f1   = f1_score(yt,      yp, zero_division=0)
    try:    auc = roc_auc_score(yt, ypr)
    except: auc = float("nan")
    cm   = confusion_matrix(yt, yp)
    dur  = (time.time()-t0)/60

    print(f"\n  {'='*62}")
    print(f"  LOEO RESULT  ({len(df)} experiments, {df['correct'].sum()} correct)")
    print(f"  {'='*62}")
    print(f"  Accuracy   : {acc*100:.1f}%")
    print(f"  AUC        : {auc:.4f}")
    print(f"  F1         : {f1:.4f}")
    print(f"  Precision  : {prec:.4f}")
    print(f"  Recall     : {rec:.4f}")
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}  FN={cm[1,0]}  TP={cm[1,1]}")
    print(f"  Runtime    : {dur:.1f} min")

    print(f"\n  -- Comparison of aggregation rules (additional analysis) --")
    print(f"  {'Rule':<28} {'Acc':>6} {'F1':>7} {'FP':>3} {'FN':>3}")
    variants = [("mean @0.5 (default)", (df['prob'] >= 0.5).astype(int)),
                ("topk @0.5",              (df['prob_topk'] >= 0.5).astype(int)),
                ("vote @0.5",              (df['prob_vote'] >= 0.5).astype(int)),
                ("mean @validation threshold (leakage-free)", df['pred_valthr'].astype(int))]
    for name, pv in variants:
        pv = pv.values
        c = confusion_matrix(yt, pv, labels=[0, 1])
        print(f"  {name:<28} {(pv==yt).mean()*100:>5.1f}% "
              f"{f1_score(yt, pv, zero_division=0):>7.4f} {c[0,1]:>3} {c[1,0]:>3}")

    print(f"\n  -- Per class --")
    for lbl, name in [(0,"No-leak"),(1,"Leak")]:
        sub  = df[df["true"]==lbl]
        cacc = sub["correct"].mean() if len(sub) else float("nan")
        print(f"  {name}: {sub['correct'].sum()}/{len(sub)} correct ({cacc*100:.1f}%)")

    wrong = df[~df["correct"]]
    if len(wrong):
        print(f"\n  -- Wrong ({len(wrong)}) --")
        for _, r in wrong.iterrows():
            print(f"  {r['exp']:<26}  true={r['true']} pred={r['pred']} p={r['prob']:.3f}")

    print(f"\n  {'>= 95 % target reached' if acc>=0.95 else f'< 95 %  accuracy: {acc*100:.1f}%'}")
    print(f"  {'='*62}\n")

    # ---- figures
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    if len(np.unique(yt)) > 1:
        fpr, tpr, _ = roc_curve(yt, ypr)
        axes[0].plot(fpr, tpr, "steelblue", lw=2, label=f"AUC={auc:.3f}")
    axes[0].plot([0,1],[0,1],"k--",lw=0.8)
    axes[0].set(xlabel="FPR", ylabel="TPR", title=f"ROC - LOEO (n={len(df)})")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    cax = axes[1].matshow(cm, cmap="Blues")
    fig.colorbar(cax, ax=axes[1], fraction=0.046, pad=0.04)
    for (ii,jj),z in np.ndenumerate(cm):
        axes[1].text(jj,ii,str(z),ha="center",va="center",
                     color="white" if z>cm.max()/2 else "black",fontsize=14)
    axes[1].set_xticks([0,1]); axes[1].set_yticks([0,1])
    axes[1].set_xticklabels(["No-leak","Leak"])
    axes[1].set_yticklabels(["No-leak","Leak"])
    axes[1].set(xlabel="Predicted",ylabel="True",
                title=f"Confusion Matrix\nAcc={acc*100:.1f}%")

    bins = np.linspace(0,1,25)
    axes[2].hist(ypr[yt==0],bins,alpha=0.65,color="royalblue",label="No-leak",density=True)
    axes[2].hist(ypr[yt==1],bins,alpha=0.65,color="crimson",  label="Leak", density=True)
    axes[2].axvline(0.5,color="k",ls="--",lw=1.2)
    axes[2].set(xlabel="Predicted probability",ylabel="Density",title="Probability distribution")
    axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.suptitle(f"CNN+ML v3 LOEO | Lab | {run_id}  Acc={acc*100:.1f}%", y=1.02)
    plt.tight_layout()
    fp = os.path.join(FIGURES_DIR, f"cnn_ml_v3_loeo_{run_id}.png")
    plt.savefig(fp, dpi=120, bbox_inches="tight"); plt.close()
    print(f"  Figure: {fp}")

    # ---- Log
    row = pd.DataFrame({
        "run_id":[run_id],"model_type":["CNN_ML_v3_LOEO"],
        "vmd_k":[0],"stft_window":["npy"],
        "learning_rate":[CNN_LR],"epochs":[CNN_EPOCHS],"batch_size":[CNN_BATCH],
        "test_subset":["LOEO_41"],"accuracy":[acc],"precision":[prec],
        "recall":[rec],"f1_score":[f1],"roc_auc":[auc],
        "confusion_matrix_path":[fp],"roc_curve_path":[fp],
        "notes":[f"v3_LOEO {df['correct'].sum()}/{len(df)} acc={acc*100:.1f}% "
                 f"auc={auc:.4f} TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]} "
                 f"feat=512 XGB0.5+RF0.3+SVM0.2 {dur:.1f}min"]
    })
    hdr = not os.path.exists(LOG_FILE)
    row.to_csv(LOG_FILE, mode="a", header=hdr, index=False)

    dp = os.path.join(RESULTS_DIR, f"loeo_detay_{run_id}.csv")
    df.to_csv(str(_paths.result_path(f"leaknet_loeo_run{REPEAT}.csv")), index=False)
    df.to_csv(dp, index=False)
    print(f"  Log: {LOG_FILE}")
    print(f"  Details: {dp}")
    return acc, auc


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--repeat", type=int, default=1, help="repeat number used in the output file name")
    REPEAT = _ap.parse_args().repeat
    main()
