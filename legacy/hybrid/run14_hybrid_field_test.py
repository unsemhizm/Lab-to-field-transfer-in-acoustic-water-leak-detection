"""LEGACY (vendored as run for the paper): HybridLeakDetector training and field test ("run_14").

Repository changes, all mechanical: the script runs from the repository root, imports the original
model / dataset / preprocessing modules from legacy/hybrid/src, requires the GPU and writes every
output under results/runs/legacy/. Only the hydrophone-branch features (features_14_lab.npz,
features_14_hydro.npz) are used by the paper (experiments/02_lab_to_field/hybrid_branch_transfer.py).
Inputs: data/metadata.csv, data/processed/*.npy and the field depot (see data/README.md).

run_14.py — field generalisation test

Field data: data/raw/field/<field folder>/ (see lab2field.paths.FIELD_RAW)
  Hydrophones/Leak|No-Leak        : 80 WAV (4096 Hz and 8092 Hz -> 8000 Hz)
  MEMS Accelerometers/Leak|No-Leak: 20 xlsx (3000 Hz -> 800 Hz)
    MEMS sample rate source: Tariq et al., Water Practice & Technology, Vol 20 No 9, 2025

Architecture constraint (scenario B):
  Hydrophone (e.g. 1.1.01.0330.wav) and MEMS (e.g. A50_12_30_2020.xlsx) files come from
  different campaigns and cannot be paired, so a hybrid (CNN + LSTM) field test is impossible.
  Two independent single-branch tests are run instead:
    phases 3-4: CNN branch, hydrophone field test
    phases 5-6: LSTM branch, MEMS field test

Classifier training rule (advisor's protocol):
  For each branch a shallow XGBoost is trained ONLY on frozen branch features of the lab
  training data. Field data are used only in predict(), never in fit().

Outputs (under results/runs/legacy/):
  models/hybrid_run14.pt
  features_14_lab.npz    (CNN + LSTM lab feature cache)
  features_14_hydro.npz  (CNN field feature cache)
  features_14_mems.npz   (LSTM field feature cache)
  figures/field14_{hydro,mems}_{roc,confusion}.png
  experiment_log.csv     (2 rows: hydrophone + MEMS)
"""

import sys
import os

# force UTF-8 output on Windows consoles (cp1254)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import uuid
import glob
import time
import numpy as np
import pandas as pd
from fractions import Fraction
from scipy.signal import resample_poly
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, fbeta_score, roc_auc_score, brier_score_loss,
    confusion_matrix, roc_curve,
)

# ── SEED ──────────────────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from lab2field import paths as _paths  # noqa: E402
from lab2field.runtime import require_cuda as _require_cuda  # noqa: E402
os.chdir(_paths.DATA_DIR.parent)
LEGACY_OUT = str(_paths.RESULTS_DIR / 'legacy').replace('\\', '/')
from models.hybrid_model import HybridLeakDetector            # noqa: E402
from training.dataset import LeakDataset, get_dataloaders     # noqa: E402
from preprocessing.signals import (                           # noqa: E402
    preprocess_acoustic_field, preprocess_mems_field,
)

device = _require_cuda()
print(f'Device: {device}')

# Parallel per-file preprocessing (reproduction run, approved by the authors): the VMD of the field
# hydrophone files and the xlsx reads of the MEMS files run in joblib workers. Both are deterministic,
# so the results are identical to the sequential loop; exceptions are returned and handled as before.
from joblib import Parallel, delayed  # noqa: E402


def _try(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:  # handled per file in the loops below, as in the sequential code
        return e


def _parallel_map(fn, files, **k):
    return dict(zip(files, Parallel(n_jobs=-1)(delayed(_try)(fn, f, **k) for f in files)))
os.makedirs(LEGACY_OUT + '/figures', exist_ok=True)
os.makedirs(LEGACY_OUT + '/models', exist_ok=True)

# ── CONFIGURATION ──────────────────────────────────────────────────────────────
FIELD_ROOT     = str(_paths.FIELD_RAW)
MODEL_PATH     = LEGACY_OUT + '/models/hybrid_run14.pt'
LAB_CACHE      = LEGACY_OUT + '/features_14_lab.npz'
HYDRO_CACHE    = LEGACY_OUT + '/features_14_hydro.npz'
MEMS_CACHE     = LEGACY_OUT + '/features_14_mems.npz'
CSV_PATH       = LEGACY_OUT + '/experiment_log.csv'
MEMS_SOURCE_SR = 3000   # Tariq et al., Water Practice & Technology Vol20 No9 2025
MEMS_TARGET_SR = 800
HYDRO_SR       = 8000
VMD_K          = 10
STFT_WIN       = 512
LR             = 0.0005
EPOCHS         = 40
BATCH_SIZE     = 32
# set to 2 for a quick smoke test; None uses all files
DEBUG_MAX_FILES = None

XGB_PARAMS = dict(
    n_estimators=500, max_depth=6, learning_rate=0.01,
    subsample=0.8, colsample_bytree=0.8,
    random_state=42, eval_metric='logloss', verbosity=0,
)

RUN_TAG = uuid.uuid4().hex[:8]


# ── HELPER: METRICS ─────────────────────────────────────────────────
def compute_metrics(y_true, y_prob, thr=0.5):
    """Same metric set as run_10/11: ACC/PREC/REC/F1/F2/AUC/Brier + Youden."""
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fpr_arr, tpr_arr, thr_arr = roc_curve(y_true, y_prob)
    j_scores = tpr_arr - fpr_arr
    best_idx = int(np.argmax(j_scores))
    youden_thr = float(thr_arr[best_idx])
    youden_j = float(j_scores[best_idx])

    y_pred_yj = (y_prob >= youden_thr).astype(int)
    cm_yj = confusion_matrix(y_true, y_pred_yj)
    tn_yj, fp_yj, fn_yj, tp_yj = cm_yj.ravel()

    # pct_concentrated: share of predictions in the extremes (< 0.1 or > 0.9)
    pct_conc = float(((y_prob < 0.1) | (y_prob > 0.9)).mean() * 100)

    return {
        'acc':   float(accuracy_score(y_true, y_pred)),
        'prec':  float(precision_score(y_true, y_pred, zero_division=0)),
        'rec':   float(recall_score(y_true, y_pred, zero_division=0)),
        'f1':    float(f1_score(y_true, y_pred, zero_division=0)),
        'f2':    float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        'auc':   float(roc_auc_score(y_true, y_prob)),
        'brier': float(brier_score_loss(y_true, y_prob)),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'youden_thr': youden_thr, 'youden_j': youden_j,
        'tn_yj': int(tn_yj), 'fp_yj': int(fp_yj),
        'fn_yj': int(fn_yj), 'tp_yj': int(tp_yj),
        'pct_concentrated': pct_conc,
        'fpr': fpr_arr, 'tpr': tpr_arr,
    }


# ── HELPER: SAVE FIGURES ────────────────────────────────────────────────────
def save_roc(m, title, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(m['fpr'], m['tpr'], lw=2, label=f'ROC AUC = {m["auc"]:.3f}')
    yj_idx = int(np.argmax(m['tpr'] - m['fpr']))
    ax.axvline(m['fpr'][yj_idx], ls=':', color='orange',
               label=f'Youden thr={m["youden_thr"]:.3f} (J={m["youden_j"]:.3f})')
    ax.plot([0, 1], [0, 1], '--', color='gray')
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title(title)
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()


def save_cm(m, title, path):
    cm = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['No-Leak', 'Leak'])
    ax.set_yticklabels(['No-Leak', 'Leak'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    fontsize=14, fontweight='bold',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()


def append_csv(row_dict):
    df_new = pd.DataFrame([row_dict])
    if os.path.exists(CSV_PATH):
        df_existing = pd.read_csv(CSV_PATH)
        pd.concat([df_existing, df_new], ignore_index=True).to_csv(
            CSV_PATH, index=False)
    else:
        df_new.to_csv(CSV_PATH, index=False)


# ══════════════════════════════════════════════════════════════════════════════
print('=' * 65)
print('PHASE 0 — pairing analysis: scenario B confirmed')
print('=' * 65)
print("""
Hydrophone: site + time code  (e.g. 1.1.01.0330.wav)
MEMS      : device code + date (e.g. A50_12_30_2020.xlsx)
The two formats do not belong to the same campaign; no pairing is possible.

RESULT => SCENARIO B: two independent single-branch field tests.
  - CNN branch : hydrophone (acoustic, 80 WAV)
  - LSTM branch: MEMS accelerometer (vibration, 20 xlsx)
archive/dataset_YAMnet is not used.
""")


# ══════════════════════════════════════════════════════════════════════════════
print('=' * 65)
print('PHASE 1 — HybridLeakDetector training / checkpoint loading')
print('=' * 65)

model = HybridLeakDetector().to(device)

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f'[CACHE] model loaded: {MODEL_PATH}')
else:
    print('[TRAIN] no checkpoint found — training on lab data...')
    train_loader, val_loader = get_dataloaders(
        str(_paths.METADATA), str(_paths.LAB_SPECTROGRAMS) + '/',
        batch_size=BATCH_SIZE, sensor_type='all', num_workers=0,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5)

    best_val = float('inf')
    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0.0
        for (ac, ts), lbls in train_loader:
            ac, ts, lbls = ac.to(device), ts.to(device), lbls.to(device)
            optimizer.zero_grad()
            out, _ = model(ac, ts)
            loss = criterion(out.squeeze(), lbls)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for (ac, ts), lbls in val_loader:
                ac, ts, lbls = ac.to(device), ts.to(device), lbls.to(device)
                out, _ = model(ac, ts)
                v_loss += criterion(out.squeeze(), lbls).item()

        t_loss /= len(train_loader)
        v_loss /= len(val_loader)
        scheduler.step(v_loss)

        if v_loss < best_val:
            best_val = v_loss
            torch.save(model.state_dict(), MODEL_PATH)

        if (epoch + 1) % 10 == 0:
            print(f'  Epoch {epoch+1}/{EPOCHS} '
                  f'train={t_loss:.4f} val={v_loss:.4f}')

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f'  best checkpoint loaded: {MODEL_PATH}')

model.eval()
for p in model.parameters():
    p.requires_grad_(False)


# ══════════════════════════════════════════════════════════════════════════════
print('=' * 65)
print('PHASE 2 — lab feature extraction (frozen branches, lab train/val only)')
print('=' * 65)

if os.path.exists(LAB_CACHE):
    print(f'[CACHE] {LAB_CACHE} loading...')
    lab = np.load(LAB_CACHE)
    X_tr_cnn,  X_val_cnn  = lab['X_tr_cnn'],  lab['X_val_cnn']
    X_tr_lstm, X_val_lstm = lab['X_tr_lstm'], lab['X_val_lstm']
    y_train, y_val = lab['y_train'], lab['y_val']
else:
    print('[FEATURES] passing lab data through the frozen branches...')

    def _extract(loader):
        cnn_list, lstm_list, lbl_list = [], [], []
        with torch.no_grad():
            for (ac, ts), lbls in loader:
                ac, ts = ac.to(device), ts.to(device)
                # LeakDataset already applies min-max normalisation (acoustic)
                cnn_list.append(model.cnn_branch(ac).cpu().numpy())
                lstm_list.append(model.lstm_branch(ts).cpu().numpy())
                lbl_list.append(lbls.numpy())
        return (np.vstack(cnn_list),
                np.vstack(lstm_list),
                np.concatenate(lbl_list).astype(int))

    # deterministic loader: shuffle=False, no sampler
    # with split='train' augmentation is active with p ~ 0.5; the seed is fixed
    train_ds = LeakDataset(str(_paths.METADATA), str(_paths.LAB_SPECTROGRAMS) + '/',
                           sensor_type='all', split='train')
    val_ds   = LeakDataset(str(_paths.METADATA), str(_paths.LAB_SPECTROGRAMS) + '/',
                           sensor_type='all', split='val')
    feat_tr  = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0)
    feat_val = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0)

    X_tr_cnn,  X_tr_lstm,  y_train = _extract(feat_tr)
    X_val_cnn, X_val_lstm, y_val   = _extract(feat_val)

    np.savez(LAB_CACHE,
             X_tr_cnn=X_tr_cnn,   X_val_cnn=X_val_cnn,
             X_tr_lstm=X_tr_lstm, X_val_lstm=X_val_lstm,
             y_train=y_train,     y_val=y_val)
    print(f'  cache saved: {LAB_CACHE}')

print(f'  CNN  train={X_tr_cnn.shape}  val={X_val_cnn.shape}')
print(f'  LSTM train={X_tr_lstm.shape}  val={X_val_lstm.shape}')

n_neg_tr = int((y_train == 0).sum())
n_pos_tr = int((y_train == 1).sum())
spw = n_neg_tr / n_pos_tr
print(f'  scale_pos_weight: {spw:.4f}  (neg={n_neg_tr} pos={n_pos_tr})')

# XGBoost: one per branch, lab training data ONLY
print('\n  XGBoost training (lab train)...')
xgb_cnn  = XGBClassifier(**XGB_PARAMS, scale_pos_weight=spw)
xgb_lstm = XGBClassifier(**XGB_PARAMS, scale_pos_weight=spw)
xgb_cnn.fit(X_tr_cnn,  y_train)
xgb_lstm.fit(X_tr_lstm, y_train)

# lab validation baseline (reference for comparison)
prob_val_cnn  = xgb_cnn.predict_proba(X_val_cnn)[:, 1]
prob_val_lstm = xgb_lstm.predict_proba(X_val_lstm)[:, 1]
m_vc = compute_metrics(y_val, prob_val_cnn)
m_vl = compute_metrics(y_val, prob_val_lstm)
print(f'  Lab Val CNN-only : AUC={m_vc["auc"]:.4f}  F1={m_vc["f1"]:.4f}  '
      f'Brier={m_vc["brier"]:.4f}')
print(f'  Lab Val LSTM-only: AUC={m_vl["auc"]:.4f}  F1={m_vl["f1"]:.4f}  '
      f'Brier={m_vl["brier"]:.4f}')


# ══════════════════════════════════════════════════════════════════════════════
print()
print('=' * 65)
print('PHASE 3 — CNN branch: hydrophone field feature extraction')
print('=' * 65)

if os.path.exists(HYDRO_CACHE):
    print(f'[CACHE] {HYDRO_CACHE} loading...')
    hc = np.load(HYDRO_CACHE, allow_pickle=True)
    X_hydro    = hc['X']
    y_hydro    = hc['y']
    groups_h   = hc['groups']
    n_skip_h   = int(hc['n_skipped'])
else:
    X_h, y_h, g_h = [], [], []
    n_skip_h = 0

    for lbl_int, lbl_dir in [(1, 'Leak'), (0, 'No-Leak')]:
        files = sorted(
            glob.glob(f'{FIELD_ROOT}/Hydrophones/{lbl_dir}/*.wav'))
        if DEBUG_MAX_FILES:
            files = files[:DEBUG_MAX_FILES]

        _pre = _parallel_map(preprocess_acoustic_field, files, target_sr=HYDRO_SR)
        for fpath in files:
            fname = os.path.basename(fpath)
            # sub-site group: first two parts of the file name (e.g. "1.1", "2.3")
            sub_site = '.'.join(fname.split('.')[:2])
            t0 = time.time()
            try:
                specs = _pre[fpath]
                if isinstance(specs, Exception):
                    raise specs
            except Exception as e:
                print(f'  [SKIP] {fname}: {e}')
                n_skip_h += 1
                continue

            for spec in specs:
                # min-max normalisation to [0, 1], identical to dataset.py
                t = torch.from_numpy(spec).float().unsqueeze(0).unsqueeze(0)
                t = t.to(device)
                t_min, t_max = t.min(), t.max()
                if t_max - t_min > 1e-8:
                    t = (t - t_min) / (t_max - t_min)
                with torch.no_grad():
                    feat = model.cnn_branch(t).squeeze(0).cpu().numpy()
                X_h.append(feat)
                y_h.append(lbl_int)
                g_h.append(f'{lbl_dir}_{sub_site}')

            print(f'  [{lbl_dir}] {fname} → {len(specs)} windows '
                  f'({time.time()-t0:.1f}s)')

    X_hydro  = np.array(X_h)
    y_hydro  = np.array(y_h)
    groups_h = np.array(g_h)
    np.savez(HYDRO_CACHE,
             X=X_hydro, y=y_hydro, groups=groups_h,
             n_skipped=np.array(n_skip_h))
    print(f'\n  skipped files: {n_skip_h} | cache: {HYDRO_CACHE}')

n_h_subsites = len(set(groups_h))
print(f'hydrophone features: {X_hydro.shape} | '
      f'Leak={y_hydro.sum():.0f} No-Leak={(1-y_hydro).sum():.0f} '
      f'| skipped={n_skip_h}')


# ══════════════════════════════════════════════════════════════════════════════
print()
print('=' * 65)
print('PHASE 4 — CNN branch: hydrophone field test (predict only)')
print('=' * 65)

prob_h = xgb_cnn.predict_proba(X_hydro)[:, 1]
m_h = compute_metrics(y_hydro, prob_h)

print(f'  Accuracy  : {m_h["acc"]:.4f}')
print(f'  Precision : {m_h["prec"]:.4f}')
print(f'  Recall    : {m_h["rec"]:.4f}')
print(f'  F1        : {m_h["f1"]:.4f}')
print(f'  F2        : {m_h["f2"]:.4f}')
print(f'  ROC-AUC   : {m_h["auc"]:.4f}')
print(f'  Brier     : {m_h["brier"]:.4f}')
print(f'  pct_conc  : {m_h["pct_concentrated"]:.1f}%')
print(f'  (thr=0.5) TN={m_h["tn"]} FP={m_h["fp"]} '
      f'FN={m_h["fn"]} TP={m_h["tp"]}')
print(f'  Youden    thr={m_h["youden_thr"]:.4f} (J={m_h["youden_j"]:.4f}): '
      f'TN={m_h["tn_yj"]} FP={m_h["fp_yj"]} '
      f'FN={m_h["fn_yj"]} TP={m_h["tp_yj"]}')

roc_h_path = LEGACY_OUT + '/figures/field14_hydro_roc.png'
cm_h_path  = LEGACY_OUT + '/figures/field14_hydro_confusion.png'
save_roc(m_h, 'CNN branch — hydrophone field test\nROC curve', roc_h_path)
save_cm(m_h,  'CNN branch — hydrophone field test\n'
              'confusion matrix (thr=0.5)', cm_h_path)

notes_h = (
    f'field_CNN_branch | scenario_B | '
    f'brier={m_h["brier"]:.4f} | f2={m_h["f2"]:.4f} | '
    f'pct_concentrated={m_h["pct_concentrated"]:.1f}% | '
    f'youden_thr={m_h["youden_thr"]:.4f} (J={m_h["youden_j"]:.4f}) | '
    f'yj: TN={m_h["tn_yj"]} FP={m_h["fp_yj"]} '
    f'FN={m_h["fn_yj"]} TP={m_h["tp_yj"]} | '
    f'n_unique_subsites={n_h_subsites} | hydro_sr=4096+8092->8000Hz | '
    f'lab_val_ref: AUC={m_vc["auc"]:.4f} F1={m_vc["f1"]:.4f} | '
    f'n_estimators=500 max_depth=6 | spw={spw:.4f}'
)
append_csv({
    'run_id': RUN_TAG + '_h',
    'model_type': 'Hybrid_CNN_FieldTest_Hydrophone',
    'vmd_k': VMD_K, 'stft_window': STFT_WIN,
    'learning_rate': LR, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
    'test_subset': 'field_test_hydrophone',
    'accuracy':   round(m_h['acc'],  6),
    'precision':  round(m_h['prec'], 6),
    'recall':     round(m_h['rec'],  6),
    'f1_score':   round(m_h['f1'],   6),
    'roc_auc':    round(m_h['auc'],  6),
    'confusion_matrix_path': cm_h_path,
    'roc_curve_path':        roc_h_path,
    'notes': notes_h,
})
print(f'  experiment_log.csv updated.')


# ══════════════════════════════════════════════════════════════════════════════
print()
print('=' * 65)
print('PHASE 5 — LSTM branch: MEMS field feature extraction')
print('=' * 65)
print(f'  MEMS SR: {MEMS_SOURCE_SR} Hz → {MEMS_TARGET_SR} Hz '
      f'(resample_poly up=4 down=15)')
print(f'  source: Tariq et al., Water Practice & Technology, Vol 20 No 9, 2025')

# lab accelerometer std: dynamic reference for the gravity correction.
# computed from the processed lab data instead of a hard-coded constant (reproducibility).
_lab_acc_arrs = []
for _fp in sorted(glob.glob(str(_paths.LAB_SPECTROGRAMS) + '/*_A*.npy')):
    _arr = np.load(_fp, mmap_mode='r')
    _lab_acc_arrs.append(_arr.ravel())
lab_std_mems = float(np.concatenate(_lab_acc_arrs).std())
print(f'  lab accelerometer std (gravity correction reference): {lab_std_mems:.5f}')

# phase-5 inline constants (same logic as in preprocess_mems_field)
_frac_mems   = Fraction(MEMS_TARGET_SR, MEMS_SOURCE_SR)   # 4/15
_win_size_m  = MEMS_TARGET_SR                              # 800 sample
_step_m      = _win_size_m // 2                            # 400 sample
_min_src_m   = int(np.ceil(_win_size_m * MEMS_SOURCE_SR / MEMS_TARGET_SR))

# gravity offset: THEORETICAL value 1.0 (standard gravity, in g instead of m/s^2).
# why not the measured mean (0.9936)? A constant computed from the test data
# would leak test-set information into the preprocessing (data leakage).
# the physical constant 1.0 is sample-independent, reproducible and usable in deployment.
# principle: never derive a constant from a single sample.
GRAVITY_OFFSET_G = 1.0
print(f'  gravity offset (theoretical): {GRAVITY_OFFSET_G} g')

if os.path.exists(MEMS_CACHE):
    print(f'[CACHE] {MEMS_CACHE} loading...')
    mc = np.load(MEMS_CACHE, allow_pickle=True)
    X_mems    = mc['X']
    y_mems    = mc['y']
    groups_m  = mc['groups']
    n_skip_m  = int(mc['n_skipped'])
    n_win_m   = int(mc['n_windows'])
else:
    X_m, y_m, g_m = [], [], []
    n_skip_m = 0
    n_win_m  = 0

    for lbl_int, lbl_dir in [(1, 'Leak'), (0, 'No-Leak')]:
        files = sorted(glob.glob(
            f'{FIELD_ROOT}/MEMS Accelerometers/{lbl_dir}/*.xlsx'))
        if DEBUG_MAX_FILES:
            files = files[:DEBUG_MAX_FILES]

        _xlsx = _parallel_map(pd.read_excel, files)
        for fpath in files:
            fname = os.path.basename(fpath)
            t0 = time.time()
            try:
                # inline MEMS block processing, including the gravity correction.
                # used instead of preprocess_mems_field so that signals.py
                # does not depend on the lab-specific constant (lab_std_mems).
                _df = _xlsx[fpath]
                if isinstance(_df, Exception):
                    raise _df
                _mask = pd.to_numeric(_df.iloc[:, 0], errors='coerce').notna()
                _df = _df[_mask].copy()
                _dp = pd.to_numeric(_df.iloc[:, 0]).values
                _vals = pd.to_numeric(_df.iloc[:, 1], errors='coerce').values
                _breaks = np.where(np.diff(_dp) > 1)[0] + 1
                _starts = np.concatenate([[0], _breaks])
                _ends = np.concatenate([_breaks, [len(_dp)]])
                windows = []
                for _s, _e in zip(_starts, _ends):
                    _blk = _vals[_s:_e].astype(np.float64)
                    if len(_blk) < _min_src_m:
                        continue
                    if np.isnan(_blk).any():
                        _nans = np.isnan(_blk)
                        if _nans.all():
                            continue
                        _idx = np.arange(len(_blk))
                        _blk[_nans] = np.interp(
                            _idx[_nans], _idx[~_nans], _blk[~_nans])
                    # gravity correction: subtract the theoretical 1 g offset, scale by lab_std_mems.
                    # GRAVITY_OFFSET_G = 1.0 (a theoretical constant, not taken from test data).
                    _blk_std = _blk.std()
                    if _blk_std > 1e-10:
                        _blk = (_blk - GRAVITY_OFFSET_G) / _blk_std * lab_std_mems
                    _ds = resample_poly(
                        _blk,
                        up=_frac_mems.numerator,
                        down=_frac_mems.denominator,
                    )
                    for _i in range(0, len(_ds) - _win_size_m + 1, _step_m):
                        windows.append(_ds[_i:_i + _win_size_m])
            except Exception as e:
                print(f'  [SKIP] {fname}: {e}')
                n_skip_m += 1
                continue

            if len(windows) == 0:
                print(f'  [EMPTY] {fname}: no valid window, skipped')
                n_skip_m += 1
                continue

            for w in windows:
                t = torch.from_numpy(
                    w.astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    feat = model.lstm_branch(t).squeeze(0).cpu().numpy()
                X_m.append(feat)
                y_m.append(lbl_int)
                g_m.append(f'{lbl_dir}_{fname}')

            n_win_m += len(windows)
            print(f'  [{lbl_dir}] {fname} → {len(windows)} windows '
                  f'({time.time()-t0:.1f}s)')

    X_mems   = np.array(X_m)
    y_mems   = np.array(y_m)
    groups_m = np.array(g_m)
    np.savez(MEMS_CACHE,
             X=X_mems, y=y_mems, groups=groups_m,
             n_skipped=np.array(n_skip_m),
             n_windows=np.array(n_win_m))
    print(f'\n  skipped files: {n_skip_m} | total windows: {n_win_m} | '
          f'Cache: {MEMS_CACHE}')

n_m_files = len(set(groups_m))
print(f'MEMS features: {X_mems.shape} | '
      f'Leak={y_mems.sum():.0f} No-Leak={(1-y_mems).sum():.0f} '
      f'| skipped={n_skip_m}')


# ══════════════════════════════════════════════════════════════════════════════
print()
print('=' * 65)
print('PHASE 6 — LSTM branch: MEMS field test (predict only)')
print('=' * 65)

# class check: the AUC needs at least two classes
if len(np.unique(y_mems)) < 2:
    print('  WARNING: the MEMS data contain one class only — no AUC, '
          'skipping.')
else:
    prob_m = xgb_lstm.predict_proba(X_mems)[:, 1]
    m_m = compute_metrics(y_mems, prob_m)

    print(f'  Accuracy  : {m_m["acc"]:.4f}')
    print(f'  Precision : {m_m["prec"]:.4f}')
    print(f'  Recall    : {m_m["rec"]:.4f}')
    print(f'  F1        : {m_m["f1"]:.4f}')
    print(f'  F2        : {m_m["f2"]:.4f}')
    print(f'  ROC-AUC   : {m_m["auc"]:.4f}')
    print(f'  Brier     : {m_m["brier"]:.4f}')
    print(f'  pct_conc  : {m_m["pct_concentrated"]:.1f}%')
    print(f'  (thr=0.5) TN={m_m["tn"]} FP={m_m["fp"]} '
          f'FN={m_m["fn"]} TP={m_m["tp"]}')
    print(f'  Youden    thr={m_m["youden_thr"]:.4f} (J={m_m["youden_j"]:.4f}): '
          f'TN={m_m["tn_yj"]} FP={m_m["fp_yj"]} '
          f'FN={m_m["fn_yj"]} TP={m_m["tp_yj"]}')

    roc_m_path = LEGACY_OUT + '/figures/field14_mems_roc.png'
    cm_m_path  = LEGACY_OUT + '/figures/field14_mems_confusion.png'
    save_roc(m_m, 'LSTM branch — MEMS field test\nROC curve', roc_m_path)
    save_cm(m_m,  'LSTM branch — MEMS field test\n'
                  'confusion matrix (thr=0.5)', cm_m_path)

    notes_m = (
        f'field_LSTM_branch | scenario_B | '
        f'brier={m_m["brier"]:.4f} | f2={m_m["f2"]:.4f} | '
        f'pct_concentrated={m_m["pct_concentrated"]:.1f}% | '
        f'youden_thr={m_m["youden_thr"]:.4f} (J={m_m["youden_j"]:.4f}) | '
        f'yj: TN={m_m["tn_yj"]} FP={m_m["fp_yj"]} '
        f'FN={m_m["fn_yj"]} TP={m_m["tp_yj"]} | '
        f'n_files={n_m_files} | '
        f'mems_sr={MEMS_SOURCE_SR}->{MEMS_TARGET_SR}Hz resample_poly(up=4 down=15) | '
        f'MEMS_SR=3000Hz: Tariq et al. WP&T Vol20No9 2025 | '
        f'lab_val_ref: AUC={m_vl["auc"]:.4f} F1={m_vl["f1"]:.4f} | '
        f'n_estimators=500 max_depth=6 | spw={spw:.4f}'
    )
    append_csv({
        'run_id': RUN_TAG + '_m',
        'model_type': 'Hybrid_LSTM_FieldTest_MEMS',
        'vmd_k': VMD_K, 'stft_window': STFT_WIN,
        'learning_rate': LR, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'test_subset': 'field_test_mems',
        'accuracy':   round(m_m['acc'],  6),
        'precision':  round(m_m['prec'], 6),
        'recall':     round(m_m['rec'],  6),
        'f1_score':   round(m_m['f1'],   6),
        'roc_auc':    round(m_m['auc'],  6),
        'confusion_matrix_path': cm_m_path,
        'roc_curve_path':        roc_m_path,
        'notes': notes_m,
    })
    print(f'  experiment_log.csv updated.')


# ══════════════════════════════════════════════════════════════════════════════
print()
print('=' * 65)
print('SUMMARY — field generalisation test')
print('=' * 65)
print(f'  run_tag : {RUN_TAG}')
print()

_hdr = f'  {"Branch":<22} {"Test":<28} {"AUC":>6} {"F1":>6} {"Recall":>7} {"Brier":>7}'
_sep = '  ' + '-' * 75
print(_hdr); print(_sep)
print(f'  {"CNN (Lab Val ref)":<22} {"lab_internal_val":<28} '
      f'{m_vc["auc"]:>6.4f} {m_vc["f1"]:>6.4f} '
      f'{m_vc["rec"]:>7.4f} {m_vc["brier"]:>7.4f}')
print(f'  {"CNN (Hydrophone)":<22} {"field_test_hydrophone":<28} '
      f'{m_h["auc"]:>6.4f} {m_h["f1"]:>6.4f} '
      f'{m_h["rec"]:>7.4f} {m_h["brier"]:>7.4f}')
print(_sep)
print(f'  {"LSTM (Lab Val ref)":<22} {"lab_internal_val":<28} '
      f'{m_vl["auc"]:>6.4f} {m_vl["f1"]:>6.4f} '
      f'{m_vl["rec"]:>7.4f} {m_vl["brier"]:>7.4f}')

if len(np.unique(y_mems)) >= 2:
    print(f'  {"LSTM (MEMS)":<22} {"field_test_mems":<28} '
          f'{m_m["auc"]:>6.4f} {m_m["f1"]:>6.4f} '
          f'{m_m["rec"]:>7.4f} {m_m["brier"]:>7.4f}')
else:
    print(f'  {"LSTM (MEMS)":<22} {"field_test_mems":<28} '
          f'{"N/A (one class)":>35}')

print()
print('Done.')
