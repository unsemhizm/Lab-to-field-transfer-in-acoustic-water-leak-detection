"""All figures of the paper, drawn from result files.

    python figures/make_figures.py                 # from results/reference (the numbers in the paper)
    python figures/make_figures.py --source runs   # from a fresh run in results/runs

Style: one sans-serif face (Arial) at 7-8 pt, thin lines, no fills behind text, a colour-blind-safe
palette (Okabe & Ito) with fixed meanings, and grey for references (chance, zero-shot, signal-free rule).
Labels are Turkish because the manuscript is; change TEXT below for another language.
Outputs: figures/output/<name>.png (600 dpi) and .pdf (vector).
"""
from __future__ import annotations

import argparse
from decimal import ROUND_HALF_UP, Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from lab2field.paths import FIGURES_DIR, REFERENCE_DIR, RESULTS_DIR  # noqa: E402

# ----------------------------------------------------------------------------- style
INK, INK2, RULE, GRIDC = "#1a1a1a", "#5f5f5f", "#9e9e9e", "#e6e6e6"
BLUE, VERM, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#7a7a7a"
LEAK, NOLEAK = VERM, BLUE                                  # class colours, used in every figure
METHOD = {"zero": GREY, "field": GREEN, "prior": BLUE, "finetune": VERM, "aug": PURPLE}
WIDTH = 16.0 / 2.54                                        # print width in inches (16 cm)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
    "axes.titlesize": 8, "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.labelsize": 7.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "legend.fontsize": 7, "legend.frameon": False, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False, "savefig.dpi": 600,
})

SOURCE = "reference"
RUN_NAMES = {   # reference file -> file written by a fresh run (column names differ; see docs/reference_map.md)
    "experiment_75_unlabeled_methods_site_scores.csv": "unlabeled_methods_sites.csv",
}


def rd(name: str) -> pd.DataFrame:
    if SOURCE == "runs" and name in RUN_NAMES:
        return pd.read_csv(RESULTS_DIR / RUN_NAMES[name])
    return pd.read_csv(REFERENCE_DIR / name)


def f3(v) -> str:
    return str(Decimal(str(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRIDC, lw=0.5)
    ax.set_axisbelow(True)


def chance(ax, vertical=False):
    (ax.axvline if vertical else ax.axhline)(0.5, color=RULE, lw=0.7, ls=(0, (2, 2)), zorder=1)


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print("saved", name)


# ----------------------------------------------------------------------------- schematic helpers
def _pt(ax, points):
    """Vertical size of `points` typographic points in data units of a 0-100 canvas."""
    return points / 72.0 / ax.figure.get_size_inches()[1] * 100.0 / ax.get_position().height


def node(ax, x, y, w, h, title, body="", fs=6.8):
    """Outlined box: bold title on top, grey body lines underneath, block centred vertically."""
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=INK2, lw=0.6))
    lines = body.count("\n") + 1 if body else 0
    lh = _pt(ax, fs * 1.3)
    top = y + h / 2 + (lh * (1 + lines)) / 2
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=fs, color=INK, fontweight="bold")
    if body:
        ax.text(x + w / 2, top - lh * 1.05, body, ha="center", va="top", fontsize=fs - 0.5, color=INK2, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6, shrinkA=0, shrinkB=0))


def canvas(h):
    fig = plt.figure(figsize=(WIDTH, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


# ----------------------------------------------------------------------------- Figure 1
def fig01():
    cols = [("S1", "Laboratuvar modeli\nsahaya aktarılıyor mu?", "Bölüm 3.3",
             [("Laboratuvar doğrulaması", "40 senaryo, senaryo-dışı (LOEO)"),
              ("Sahaya doğrudan aktarım", "18 hidrofon noktası,\nsaha etiketi kullanılmaz"),
              ("Sinyalsiz taban", "yalnız WAV başlığı:\n4096 Hz → 1, 8092 Hz → 0.5")]),
            ("S2", "Yüksek saha başarısı\nnereden geliyor?", "Bölüm 3.4",
             [("Bölme merdiveni", "30 istasyon:\npencere → dosya → istasyon"),
              ("Doğrusal tanı testleri", "gömmelerde kaçak, cihaz\nve kayıt saati"),
              ("Kontrollü kanal deneyi", "yalnız laboratuvar,\nsınıfa bağlı süzgeç")]),
            ("S3", "Düzeltmeler ne kadar\nişe yarıyor?", "Bölüm 3.5",
             [("Etiketsiz düzeltmeler", "kanal artırımı, CORAL,\ncihaz bazlı z-skor"),
              ("Az etiketli uyarlama", "8092 Hz alt kümesi:\n2 kaçaklı + 2 sağlam nokta"),
              ("Sınır kontrolleri", "saf gece, iç içe LOSO,\nkaydedici LOSO")])]
    fig, ax = canvas(3.0)
    w, gap = 30.0, 5.0
    for i, (q, title, sec, items) in enumerate(cols):
        x = i * (w + gap)
        ax.text(x, 97, q, fontsize=8.5, fontweight="bold", color=INK, va="top")
        ax.text(x + 5, 97, title, fontsize=7.4, color=INK, va="top", linespacing=1.2)
        ax.text(x + 5, 85, sec, fontsize=6.6, color=INK2, va="top")
        ax.plot([x, x + w], [79.5, 79.5], color=INK, lw=0.8)
        for j, (head, body) in enumerate(items):
            y = 74 - j * 21
            ax.text(x, y, str(3 * i + j + 1), fontsize=6.8, color=INK2, va="top")
            ax.text(x + 3.2, y, head, fontsize=7.0, color=INK, va="top", fontweight="bold")
            ax.text(x + 3.2, y - 5.5, body, fontsize=6.5, color=INK2, va="top", linespacing=1.25)
        if i < 2:
            arrow(ax, x + w + 1.0, 45, x + w + gap - 1.0, 45)
    ax.plot([0, 100], [11, 11], color=RULE, lw=0.5)
    ax.text(0, 8, "Değerlendirme birimi: senaryo (40), saha noktası (18), istasyon (30); pencere değil.\n"
                  "Ölçüt: model sinyalsiz tabanı geçmeli ve tek cihazlı alt kümede şans düzeyinin üstünde kalmalı.",
            fontsize=6.5, color=INK2, va="top", linespacing=1.3)
    save(fig, "fig01_evaluation_framework")


# ----------------------------------------------------------------------------- Figure 2
def fig02():
    fig, ax = canvas(4.1)
    ax.text(0, 99, "(a) Yerel hat, 8000 Hz: projenin boruya özgü ağları (S1)", fontsize=7.8, color=INK, va="top")
    h = 12
    node(ax, 0, 77, 16, h, "Hidrofon", "8000 Hz, 1 sn")
    node(ax, 21, 77, 19, h, "Spektrogram", "STFT 512 / 128\n[0, 1] ölçekleme")
    node(ax, 45, 77, 19, h, "2B ResNet", "32→64→128→256")
    node(ax, 0, 60, 16, h, "İvmeölçer", "yalnız laboratuvar")
    node(ax, 21, 60, 19, h, "Zaman serisi", "z-skor, 1 sn")
    node(ax, 45, 60, 19, h, "1B ResNet", "32→64→128→256")
    node(ax, 71, 63, 29, 23, "LeakNet birleşimi", "256 + 256 → 512\n→ 256 → 64 → 1\nsahada yalnız hidrofon kolu")
    for yy in (83, 66):
        arrow(ax, 16, yy, 21, yy)
        arrow(ax, 40, yy, 45, yy)
    arrow(ax, 64, 83, 71, 79)
    arrow(ax, 64, 66, 71, 70)
    ax.text(0, 54.5, "HybridLeakDetector: VMD (K = 10) ve STFT → 2B CNN (128) ile ivmeölçer LSTM (32) → XGBoost;\n"
                     "sahada yalnız hidrofon kolu.", fontsize=6.5, color=INK2, va="top", linespacing=1.3)
    ax.plot([0, 100], [45.5, 45.5], color=RULE, lw=0.5)
    ax.text(0, 43, "(b) Ortak hat, 4096 Hz: bütün modeller (S1-S3)", fontsize=7.8, color=INK, va="top")
    node(ax, 0, 11, 15, 17, "Ham kayıt", "laboratuvar,\nhidrofon,\nkaydedici")
    node(ax, 20, 9, 19, 21, "Ortak ön işleme", "4096 Hz\n50-1946 Hz süzgeç\nRMS = 0.05\npencere 1 / 2 sn")
    node(ax, 45, 25, 24, 10, "Ortak-bant 2B ResNet", "256 boyutlu öznitelik")
    node(ax, 45, 14, 24, 10, "PANNs CNN14 (dondurulmuş)", "2048 boyutlu gömme")
    node(ax, 45, 3, 24, 10, "El yapımı öznitelikler", "F68 (68), INV (57)")
    node(ax, 75, 5, 25, 28, "Sınıflandırıcı", "L2-LR, MLP, XGBoost\nLR-PRIOR (Eşitlik 1)\n\nbirim puanı = pencere\npuanlarının ortalaması")
    arrow(ax, 15, 19.5, 20, 19.5)
    for yy, target in ((30, 27), (19, 19), (8, 10)):
        arrow(ax, 39, 19.5, 45, yy)
        arrow(ax, 69, yy, 75, target)
    save(fig, "fig02_pipelines_and_models")


# ----------------------------------------------------------------------------- Figure 3
def fig03():
    rungs = [("1", "%50 örtüşmeli pencere bölmesi", "aynı örnekler ve aynı istasyon", "overlap"),
             ("2", "ayrık pencere bölmesi", "aynı kayıt ve istasyonun arka plan sesi", "disjoint"),
             ("3", "dosya (tam kayıt) bölmesi", "aynı istasyonun diğer dosyaları", "file"),
             ("4", "istasyon-dışı bölme (LOSO)", "yalnız cihaz tipi", "loso")]
    fig, ax = canvas(2.7)
    ax.text(31, 99, "İstasyon 1", fontsize=7, color=INK2, ha="center", va="top")
    ax.text(51, 99, "İstasyon 2", fontsize=7, color=INK2, ha="center", va="top")
    ax.text(71, 99, "İstasyon 3", fontsize=7, color=INK2, ha="center", va="top")
    ax.text(84, 99, "Eğitim ile testin paylaştığı", fontsize=7, color=INK2, va="top")
    test_pattern = {"overlap": [1, 0, 1, 0, 1, 0], "disjoint": [0, 1, 0, 1, 0, 0], "file": None, "loso": None}
    for i, (num, name, shared, kind) in enumerate(rungs):
        y = 80 - i * 22
        ax.text(0, y + 4, f"Basamak {num}", fontsize=7.4, color=INK, va="center", fontweight="bold")
        ax.text(0, y - 3, name, fontsize=6.9, color=INK2, va="center")
        for s in range(3):
            xs = 23 + s * 20
            for k in range(6):
                if kind == "file":
                    is_test = (k >= 3) if s != 1 else False
                elif kind == "loso":
                    is_test = s == 2
                else:
                    is_test = bool(test_pattern[kind][(k + s) % 6])
                xx = xs + k * 2.6
                yy = y - 3 + (1.6 if kind == "overlap" and k % 2 else 0)
                ax.add_patch(Rectangle((xx, yy), 2.3 if kind != "overlap" else 3.2, 7, fc=INK if is_test else "white",
                                       ec=INK2, lw=0.5, alpha=0.85 if (kind == "overlap" and is_test) else 1))
        ax.text(84, y + 0.5, shared, fontsize=6.9, color=INK, va="center")
    ax.add_patch(Rectangle((23, 2.5), 2.3, 4, fc="white", ec=INK2, lw=0.5))
    ax.text(26.3, 4.5, "eğitim penceresi", fontsize=6.8, color=INK2, va="center")
    ax.add_patch(Rectangle((43, 2.5), 2.3, 4, fc=INK, ec=INK2, lw=0.5))
    ax.text(46.3, 4.5, "test penceresi", fontsize=6.8, color=INK2, va="center")
    save(fig, "fig03_split_ladder_schematic")


# ----------------------------------------------------------------------------- Figure 4
def fig04():
    l1, l2 = rd("loeo_detay_44828027.csv"), rd("loeo_detay_c8612ab3.csv")
    ps = rd("shortcut-field-transfer-per-site.csv")
    hy = rd("experiment_72_hybrid_site_scores.csv")
    a = ps[ps.model == "lab_only"]
    rule = np.where(a.sr == 4096, 1.0, 0.5)
    fig, (A, B) = plt.subplots(1, 2, figsize=(WIDTH, 3.2))
    for d, lab, ls in ((l1, "LeakNet, 1. tekrar", "-"), (l2, "LeakNet, 2. tekrar", (0, (3, 1.5)))):
        f, t, _ = roc_curve(d.true, d.prob)
        A.plot(f, t, color=INK, ls=ls, label=f"{lab}  (AUC {f3(roc_auc_score(d.true, d.prob))})")
    A.set_title("(a) Laboratuvar, 40 senaryo (LOEO)")
    for y, s, lab, c, ls in ((hy.y, hy.score, "HybridLeakDetector, yerel hat", VERM, "-"),
                             (a.y, a.p_leak, "PANNs + L2-LR, ortak hat", BLUE, "-"),
                             (a.y, rule, "sinyalsiz kural (yalnız WAV başlığı)", GREY, (0, (3, 1.5)))):
        f, t, _ = roc_curve(y, s)
        B.plot(f, t, color=c, ls=ls, label=f"{lab}  (AUC {f3(roc_auc_score(y, s))})")
    B.set_title("(b) Saha, 18 nokta, etiketsiz aktarım")
    for ax in (A, B):
        ax.plot([0, 1], [0, 1], color=RULE, lw=0.6, ls=(0, (1, 2)))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("yanlış alarm oranı (1 - özgüllük)")
        ax.set_ylabel("duyarlılık")
        ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=2.2)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig04_lab_and_field_roc")


# ----------------------------------------------------------------------------- Figure 5
def fig05():
    d = rd("experiment_71_spectral_profiles.csv")
    groups = [("(a) Laboratuvar, 8000 Hz", [("Laboratuvar kaçaklı", "kaçaklı", LEAK, "-"), ("Laboratuvar sağlam", "sağlam", NOLEAK, "-")]),
              ("(b) Saha hidrofonları", [("Saha Leak_1 (4096 Hz)", "kaçaklı, 4096 Hz", LEAK, "-"),
                                          ("Saha Leak_3 (8092 Hz)", "kaçaklı, 8092 Hz", LEAK, (0, (3, 1.5))),
                                          ("Saha No-Leak_2 (8092 Hz)", "sağlam, 8092 Hz", NOLEAK, (0, (3, 1.5)))])]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    for ax, (title, lines) in zip(axes, groups):
        ax.axvspan(50, 1946, color="#f4f4f4", lw=0, zorder=0)
        for key, lab, c, ls in lines:
            s = d[(d.group == key) & (d.freq_hz >= 20)]
            ax.plot(s.freq_hz, s.psd_db, color=c, ls=ls, lw=1.1, label=f"{lab}, {int(s.n_files.iloc[0])} dosya")
        ax.axvline(2048, color=INK2, lw=0.6, ls=(0, (4, 2)))
        ax.text(2090, 0.55 if ax is axes[0] else 0.96, "2048 Hz: 4096 Hz kaydın\nüst sınırı", transform=ax.get_xaxis_transform(),
                fontsize=6.6, color=INK2, va="center" if ax is axes[0] else "top")
        ax.text(998, 0.96, "ortak bant 50-1946 Hz", transform=ax.get_xaxis_transform(), fontsize=6.6, color=INK2, ha="center", va="top")
        ax.set_xlim(0, 4000)
        ax.set_xlabel("frekans (Hz)")
        ax.set_title(title)
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88)) if ax is axes[0] else ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=6.3, handlelength=1.6)
        grid(ax)
    axes[0].set_ylabel("ortalama güç yoğunluğu (dB)")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig05_spectral_profiles")


# ----------------------------------------------------------------------------- Figure 6
def fig06():
    inj = rd("shortcut-injection-results.csv").sort_values("rho")
    mit = rd("shortcut-mitigation-results.csv")
    aug = mit[mit.method == "aug"].sort_values("rho")
    sen = rd("shortcut-strength-sensitivity-results.csv")
    sen = sen[sen.rho == 1.0]
    fig = plt.figure(figsize=(WIDTH, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.62, 1.2], hspace=0.45, wspace=0.12)
    S = fig.add_subplot(gs[0, :])
    S.set_xlim(0, 100)
    S.set_ylim(0, 100)
    S.axis("off")
    S.text(0, 104, "(a) Deney düzeni (yalnız laboratuvar kayıtları)", fontsize=8, color=INK, va="bottom")
    S.text(0, 88, "Eğitim", fontsize=7.4, color=INK, fontweight="bold")
    node(S, 0, 46, 14, 30, "kaçaklı kayıt")
    node(S, 0, 6, 14, 30, "sağlam kayıt")
    node(S, 19, 46, 21, 30, "kanal A", "900 Hz alçak geçiren")
    node(S, 19, 6, 21, 30, "kanal B", "120 Hz yüksek geçiren")
    arrow(S, 14, 61, 19, 61)
    arrow(S, 14, 21, 19, 21)
    S.text(42, 41, "kayıtların ρ oranında\nbu eşleşme,\nkalanında ters", fontsize=6.5, color=INK2, va="center", linespacing=1.25)
    arrow(S, 54, 41, 59, 41)
    S.text(60, 88, "Dışarıda tutulan senaryolarda üç test", fontsize=7.4, color=INK, fontweight="bold")
    for j, (lab, desc) in enumerate((("eşleşen", "kaçaklı → A, sağlam → B"), ("ters", "kaçaklı → B, sağlam → A"),
                                     ("bağımsız", "A ya da B, sınıftan bağımsız"))):
        S.text(60, 66 - j * 22, lab, fontsize=7.0, color=INK, fontweight="bold", va="center")
        S.text(73, 66 - j * 22, desc, fontsize=6.8, color=INK2, va="center")

    A, B = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for col, lab, c, mk in (("auc_match", "eşleşen kanal", BLUE, "o"), ("auc_swap", "ters kanal", VERM, "v"),
                            ("auc_neutral", "bağımsız kanal", GREY, "s")):
        A.errorbar(inj.rho, inj[f"{col}_mean"], yerr=inj[f"{col}_std"], color=c, marker=mk, ms=4, capsize=1.5, elinewidth=0.6, label=lab)
    A.errorbar(aug.rho, aug.auc_swap_mean, yerr=aug.auc_swap_std, color=VERM, ls=(0, (3, 1.5)), marker="v", ms=4, mfc="white",
               capsize=1.5, elinewidth=0.6, label="ters kanal, kanal artırımlı")
    A.set_xlabel("eğitimde sınıf ile kanalın örtüşme oranı (ρ)")
    A.set_ylabel("AUC (10 tohum, ort. ± SS)")
    A.set_title("(b) Sınıfa bağlı kanal süzgeci")
    A.set_xticks([0.5, 0.7, 0.9, 1.0])
    b, g = sen[sen.method == "baseline"].sort_values("contrast_db"), sen[sen.method == "aug"].sort_values("contrast_db")
    B.plot(b.contrast_db, b.auc_matched_mean, color=BLUE, marker="o", ms=4, label="eşleşen eğim")
    B.plot(b.contrast_db, b.auc_swapped_mean, color=VERM, marker="v", ms=4, label="ters eğim")
    B.plot(g.contrast_db, g.auc_swapped_mean, color=VERM, ls=(0, (3, 1.5)), marker="v", ms=4, mfc="white", label="ters eğim, kanal artırımlı")
    B.set_xlabel("50-1946 Hz bandında spektral eğim farkı (dB, ρ = 1)")
    B.set_title("(c) Yumuşak spektral eğim")
    B.tick_params(labelleft=False)
    for ax in (A, B):
        chance(ax)
        ax.set_ylim(0, 1.04)
        ax.legend(loc="lower left")
        grid(ax)
    save(fig, "fig06_channel_shortcut")


# ----------------------------------------------------------------------------- Figure 7
def fig07():
    d = rd("experiment_65_split_and_feature_ladder_gpu.csv")
    d = d[d.dataset.str.startswith("Gürültü")]
    rows = [("F68 + XGBoost", "F68", "GPU-XGB", BLUE, "o"), ("INV + XGBoost", "INV", "GPU-XGB", GREEN, "s"),
            ("PANNs + L2-LR", "PANNs", "GPU-LR", VERM, "^")]
    steps = ["%50 örtüşmeli\npencere", "ayrık\npencere", "dosya", "istasyon\n(LOSO)"]
    auc_c = ["T1_overlap_win_auc", "T2_disjoint_win_auc", "T3_recording_auc", "T4_site_loso_auc"]
    acc_c = ["T1_overlap_win_acc", "T2_disjoint_win_acc", "T3_recording_acc", "T4_site_loso_acc"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    for ax, cols, ylab, k, lim, title in ((axes[0], auc_c, "AUC", 1, (0.4, 1.03), "(a) AUC"),
                                          (axes[1], acc_c, "doğruluk (%)", 100, (40, 103), "(b) 0.5 eşiğinde doğruluk")):
        for name, feat, clf, c, mk in rows:
            r = d[d.features.str.startswith(feat) & (d.classifier == clf)].iloc[0]
            v = [r[col] * k for col in cols]
            ax.plot(range(4), v, color=c, marker=mk, ms=4, label=name)
            ax.text(3.1, v[-1], f3(v[-1]) if k == 1 else f"{v[-1]:.1f}", va="center", fontsize=6.8, color=c)
        ax.axhline(0.5 * k, color=RULE, lw=0.6, ls=(0, (2, 2)))
        ax.set_xticks(range(4), steps)
        ax.set_ylim(*lim)
        ax.set_xlim(-0.2, 3.6)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        grid(ax)
    axes[0].legend(loc="lower left")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig07_split_ladder_results")


# ----------------------------------------------------------------------------- Figure 8
def fig08():
    ps = rd("experiment_75_unlabeled_methods_site_scores.csv")
    score = "p" if "p" in ps.columns else "score"
    ps = ps.rename(columns={"unit": "group"})   # fresh runs name the site column "unit"
    a = ps[ps.method == "zero_shot"].set_index("group")
    b = ps[ps.method == "channel_aug"].set_index("group").loc[a.index]
    a = a.assign(block=np.where(a.sr == 4096, 0, np.where(a.y == 1, 1, 2)))
    order = a.sort_values(["block"]).index.tolist()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    for i, s in enumerate(order):
        c = LEAK if a.loc[s, "y"] == 1 else NOLEAK
        ax.plot([i, i], [a.loc[s, score], b.loc[s, score]], color="#c4c4c4", lw=0.8, zorder=2)
        ax.plot(i, a.loc[s, score], "o", ms=4.5, mfc="white", mec=c, mew=1.0, zorder=3)
        ax.plot(i, b.loc[s, score], "o", ms=4.5, mfc=c, mec=c, zorder=4)
    chance(ax)
    for x0, x1, lab in ((0, 6, "kaçaklı, 4096 Hz (7 nokta)"), (7, 9, "kaçaklı, 8092 Hz (3)"), (10, 17, "sağlam, 8092 Hz (8)")):
        ax.text((x0 + x1) / 2, 1.075, lab, ha="center", fontsize=6.9, color=INK2)
        ax.plot([x0 - 0.3, x1 + 0.3], [1.05, 1.05], color=RULE, lw=0.5)
        if x1 < 17:
            ax.axvline(x1 + 0.5, color=GRIDC, lw=0.6)
    ax.set_xticks(range(len(order)), [s.replace("No-Leak_", "").replace("Leak_", "") for s in order], fontsize=6.6)
    ax.set_xlabel("saha noktası (kayıt kodu)")
    ax.set_ylim(-0.03, 1.12)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("ortalama kaçak puanı")
    handles = [Line2D([], [], marker="o", ls="none", mfc="white", mec=INK2, ms=4.5, label="artırımsız (sıfır-örnekli)"),
               Line2D([], [], marker="o", ls="none", mfc=INK2, mec=INK2, ms=4.5, label="kanal artırımlı"),
               Line2D([], [], marker="o", ls="none", mfc=LEAK, mec=LEAK, ms=4.5, label="kaçaklı"),
               Line2D([], [], marker="o", ls="none", mfc=NOLEAK, mec=NOLEAK, ms=4.5, label="sağlam")]
    ax.legend(handles=handles, loc="lower left", ncol=4, bbox_to_anchor=(0.0, -0.30))
    grid(ax)
    save(fig, "fig08_channel_augmentation_sites")


# ----------------------------------------------------------------------------- Figure 9
def fig09():
    sym = rd("experiment_67_gpu_2x2_backbone_adaptation_symmetry.csv")
    sym = sym[sym.setting == "2+2"]

    def pick(bb, key):
        r = sym[sym.backbone.str.startswith(bb) & sym.method.str.contains(key, regex=False)].iloc[0]
        return r.mean_auc, r.sd_auc, r.mean_acc_05 * 100

    rows = [("sıfır-örnekli", *pick("Ortak", "Sıfır-Örnekli (Dondurulmuş L2-LR)"), METHOD["zero"]),
            ("tüm katman ince ayar", *pick("Ortak", "Uçtan Uca"), METHOD["finetune"]),
            ("son blok ince ayar", *pick("Ortak", "Son-Blok"), METHOD["finetune"]),
            ("yalnız saha, doğrusal", *pick("Ortak", "FIELD"), METHOD["field"]),
            ("LR-PRIOR", *pick("Ortak", "LR-PRIOR"), METHOD["prior"]),
            ("sıfır-örnekli", *pick("PANNs", "S0 LAB"), METHOD["zero"]),
            ("yalnız saha, doğrusal", *pick("PANNs", "FIELD"), METHOD["field"]),
            ("LR-PRIOR", *pick("PANNs", "LR-PRIOR"), METHOD["prior"])]
    fig, (A, B) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True, gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(rows))[::-1].astype(float)
    y[:5] += 0.6
    for (name, m, sd, acc, c), yy in zip(rows, y):
        A.barh(yy, m, height=0.6, color=c, zorder=3)
        A.errorbar(m, yy, xerr=[[min(sd, m)], [min(sd, 1 - m)]], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.5, zorder=4)
        A.text(0.015, yy, f3(m), va="center", fontsize=6.8, color="white", zorder=5)
        B.barh(yy, acc, height=0.6, color=c, zorder=3)
        B.text(acc + 1.2, yy, "%" + str(Decimal(str(round(acc, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)), va="center", fontsize=6.8, color=INK)
    A.set_yticks(y, [r[0] for r in rows])
    A.text(-0.02, y[0] + 0.75, "ortak-bant ResNet", transform=A.get_yaxis_transform(), ha="right", fontsize=7, color=INK, fontweight="bold")
    A.text(-0.02, y[5] + 0.75, "PANNs", transform=A.get_yaxis_transform(), ha="right", fontsize=7, color=INK, fontweight="bold")
    A.set_xlim(0, 1)
    chance(A, vertical=True)
    A.set_xlabel("ortalama AUC ± SS (84 bölme)")
    A.set_title("(a) Sıralama (AUC)")
    B.set_xlim(0, 100)
    B.set_xlabel("0.5 eşiğinde doğruluk (%)")
    B.set_title("(b) Karar eşiği (doğruluk)")
    for ax in (A, B):
        grid(ax, "x")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig09_few_label_adaptation")


# ----------------------------------------------------------------------------- Figure 10
def fig10():
    nm = rd("experiment_66_gpu_night_matched_8092.csv")
    night = nm[nm.subset.str.contains("Saf Gece")]

    def nv(key):
        r = night[night.method.str.contains(key, regex=False)].iloc[0]
        return r.site_auc, r.exact_perm_p

    bars = [("sıfır-\nörnekli", *nv("PANNs Sıfır-Örnekli (LAB)"), METHOD["zero"]),
            ("kanal\nartırımlı", *nv("Rastgele Kanal"), METHOD["aug"]),
            ("saha içi\nLOSO", *nv("Saha İçi Saf Gece LOSO"), METHOD["field"]),
            ("LR-PRIOR\n2+2 *", *nv("2+2 Saf Gece LR-PRIOR"), METHOD["prior"])]
    nes = rd("field-loso-combined-nested-per-site.csv")
    nes["block"] = np.where(nes.site.str.startswith("Leak_1"), 0, np.where(nes.y == 1, 1, 2))
    mc = rd("experiment_66_gpu_material_and_coral.csv")
    allnl = mc[mc.category.str.contains("Tüm Gürültü")]

    def nl(key):
        return float(allnl[allnl.subset_or_method.str.contains(key, regex=False)].auc_primary.iloc[0])

    lbars = [("sıfır-\nörnekli", nl("PANNs Sıfır-Örnekli"), METHOD["zero"]), ("yalnız\nsaha", nl("Saha PANNs+LR"), METHOD["field"]),
             ("LR-PRIOR", nl("LR-PRIOR"), METHOD["prior"])]
    fig, (A, B, C) = plt.subplots(1, 3, figsize=(WIDTH, 2.7), gridspec_kw={"width_ratios": [1.3, 1.0, 0.85]})
    for i, (lab, v, p, c) in enumerate(bars):
        A.bar(i, v, 0.6, color=c, zorder=3)
        A.text(i, v + 0.015, f3(v) + ("" if pd.isna(p) else f"\np = {p:.3f}"), ha="center", va="bottom", fontsize=6.6, color=INK)
    A.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=6.5)
    A.set_ylim(0, 1.18)
    A.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    A.set_ylabel("AUC")
    A.set_title("(a) Saf gece, 7 nokta")
    chance(A)

    rng = np.random.default_rng(3)
    for g, c in enumerate((LEAK, LEAK, NOLEAK)):
        v = nes[nes.block == g].score.to_numpy()
        B.plot(g + rng.uniform(-0.12, 0.12, len(v)), v, "o", ms=4.5, mfc=c, mec="white", mew=0.5, zorder=3)
    B.axhline(0.5, color=INK2, lw=0.7, ls=(0, (4, 2)))
    B.text(2.45, 0.52, "eşik 0.5", ha="right", va="bottom", fontsize=6.6, color=INK2)
    B.set_xticks(range(3), ["kaçaklı\n4096 Hz\n(7)", "kaçaklı\n8092 Hz\n(3)", "sağlam\n8092 Hz\n(8)"], fontsize=6.5)
    B.set_ylim(0, 1.0)
    B.set_xlim(-0.5, 2.5)
    B.set_ylabel("kaçak puanı")
    B.set_title("(b) İç içe LOSO, 18 nokta")

    for i, (lab, v, c) in enumerate(lbars):
        C.bar(i, v, 0.6, color=c, zorder=3)
        C.text(i, v + 0.015, f3(v), ha="center", va="bottom", fontsize=6.6, color=INK)
    C.set_xticks(range(len(lbars)), [b[0] for b in lbars], fontsize=6.5)
    C.set_ylim(0, 1.0)
    C.set_ylabel("AUC")
    C.set_title("(c) Kaydedici, 30 istasyon")
    chance(C)
    for ax in (A, B, C):
        grid(ax)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig10_adaptation_limits")


FIGURES = [fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["reference", "runs"], default="reference")
    ap.add_argument("--only", type=int, nargs="*", help="figure numbers to draw")
    args = ap.parse_args()
    SOURCE = args.source
    for i, f in enumerate(FIGURES, start=1):
        if not args.only or i in args.only:
            f()
