#!/usr/bin/env python3
"""
Advanced EEG Classification: REST vs ARITHMETIC
Ключ: субъект-инвариантные признаки + within-subject нормализация.
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import welch, coherence, butter, sosfiltfilt
from scipy.stats import kurtosis, skew

from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    GradientBoostingClassifier, RandomForestClassifier, VotingClassifier,
)
from sklearn.model_selection import (
    LeaveOneGroupOut, cross_val_predict, cross_val_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import classification_report, accuracy_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# CONFIG

PREPARED_DIR = "eeg_prepared"
FS = 500

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
}

CH = [
    "Fp1","Fp2","F3","F4","F7","F8","T3","T4",
    "C3","C4","T5","T6","P3","P4","O1","O2","Fz","Cz","Pz",
]
N_CH = len(CH)

# Функциональные группы каналов
FRONTAL    = [0,1,2,3,4,5,16]       # Fp1,Fp2,F3,F4,F7,F8,Fz
CENTRAL    = [8,9,17]               # C3,C4,Cz
PARIETAL   = [12,13,18]             # P3,P4,Pz
OCCIPITAL  = [14,15]                # O1,O2
TEMPORAL   = [6,7,10,11]            # T3,T4,T5,T6

# Пары для асимметрии (left, right)
ASYM_PAIRS = [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)]


# 
#  FEATURE EXTRACTION
# 

def bandpass(data, lo, hi, fs=FS, order=4):
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=0)


def compute_psd(data, fs=FS, nperseg=1024):
    """Welch PSD → (freqs, psd) where psd is (n_freq, n_ch)."""
    return welch(data, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=0)


def band_power(psd, freqs, lo, hi):
    """Mean power in [lo, hi] Hz band per channel → (n_ch,)."""
    mask = (freqs >= lo) & (freqs <= hi)
    return psd[mask].mean(axis=0)


def extract_spectral_features(data, fs=FS):
    """
    Subject-INVARIANT spectral features:
    - Relative band powers (% of total) ← key!
    - Band ratios (alpha/beta, theta/alpha) ← naturally normalized
    - Hemispheric asymmetry (log-ratio) ← normalized by design
    - Regional averages
    - Spectral shape (peak freq, bandwidth, entropy)
    """
    freqs, psd = compute_psd(data, fs)
    total = psd.sum(axis=0) + 1e-10   # (19,)

    feats = []
    bp = {}

    for name, (lo, hi) in BANDS.items():
        power = band_power(psd, freqs, lo, hi)    # (19,) absolute
        rel   = psd[(freqs >= lo) & (freqs <= hi)].sum(axis=0) / total  # relative
        bp[name] = power

        feats.extend(rel)                           # 19 relative powers (KEY!)

        # Regional averages (relative)
        for region_name, indices in [("frontal", FRONTAL), ("central", CENTRAL),
                            ("parietal", PARIETAL), ("occipital", OCCIPITAL),
                            ("temporal", TEMPORAL)]:
            feats.append(rel[indices].mean())        # 5 per band

    # Band ratios (subject-invariant!)
    a, b, t, d = bp["alpha"], bp["beta"], bp["theta"], bp["delta"]
    feats.extend(a / (b + 1e-10))                    # 19: alpha/beta
    feats.extend(t / (b + 1e-10))                    # 19: theta/beta
    feats.extend(t / (a + 1e-10))                    # 19: theta/alpha
    feats.extend((a + t) / (b + d + 1e-10))          # 19: (α+θ)/(β+δ)
    feats.extend(a / (a + b + t + d + 1e-10))        # 19: α fraction

    # Hemispheric asymmetry (log-ratio, inherently normalized)
    for name_b, power in bp.items():
        for l, r in ASYM_PAIRS:
            feats.append(np.log(power[r] + 1e-10) - np.log(power[l] + 1e-10))
    # 4 bands × 8 pairs = 32

    # Spectral entropy per channel
    psd_norm = psd / (psd.sum(axis=0, keepdims=True) + 1e-10)
    entropy = -(psd_norm * np.log2(psd_norm + 1e-10)).sum(axis=0)
    feats.extend(entropy)                             # 19

    # Peak alpha frequency per channel
    a_mask = (freqs >= 7) & (freqs <= 14)
    if a_mask.sum() > 0:
        peak_f = freqs[a_mask][psd[a_mask].argmax(axis=0)]
        feats.extend(peak_f)                          # 19

    return np.array(feats, dtype=np.float32)


def extract_temporal_features(data, fs=FS, seg_sec=5):
    """
    Нарезать файл на сегменты, посчитать фичи для каждого,
    взять статистики по времени (mean, std, trend, range).
    Это ловит ДИНАМИКУ внутри записи.
    """
    seg_len = int(seg_sec * fs)
    n_segs = data.shape[0] // seg_len

    seg_feats = []
    for i in range(n_segs):
        seg = data[i * seg_len : (i + 1) * seg_len]
        freqs, psd = compute_psd(seg, fs, nperseg=min(512, seg_len))
        total = psd.sum(axis=0) + 1e-10

        sf = []
        for name, (lo, hi) in BANDS.items():
            rel = psd[(freqs >= lo) & (freqs <= hi)].sum(axis=0) / total
            sf.extend(rel)  # 19 per band

        seg_feats.append(sf)

    seg_feats = np.array(seg_feats)  # (n_segs, n_feat)

    # Temporal statistics
    feats = np.concatenate([
        seg_feats.mean(axis=0),
        seg_feats.std(axis=0),
        seg_feats[-1] - seg_feats[0],           # trend (last - first)
        seg_feats.max(axis=0) - seg_feats.min(axis=0),  # range
    ])
    return feats.astype(np.float32)


def extract_connectivity_features(data, fs=FS):
    """
    Функциональная связность: когерентность между
    ключевыми парами каналов в alpha и beta диапазонах.
    """
    feats = []

    # Ключевые пары (не все 171 — только информативные)
    key_pairs = [
        (2, 3),    # F3-F4 (frontal interhemispheric)
        (12, 13),  # P3-P4 (parietal)
        (14, 15),  # O1-O2 (occipital)
        (2, 12),   # F3-P3 (fronto-parietal left)
        (3, 13),   # F4-P4 (fronto-parietal right)
        (16, 18),  # Fz-Pz (midline)
        (0, 14),   # Fp1-O1 (anterior-posterior)
        (1, 15),   # Fp2-O2
        (8, 12),   # C3-P3
        (9, 13),   # C4-P4
    ]

    for i, j in key_pairs:
        f, coh = coherence(data[:, i], data[:, j], fs=fs, nperseg=512)
        for name, (lo, hi) in BANDS.items():
            mask = (f >= lo) & (f <= hi)
            if mask.sum() > 0:
                feats.append(coh[mask].mean())

    # Covariance matrix eigenvalues (alpha-filtered)
    alpha_data = bandpass(data, 8, 13, fs)
    cov = np.cov(alpha_data.T)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    feats.extend(eigvals[:5])                # top 5 eigenvalues
    feats.append(eigvals[0] / (eigvals.sum() + 1e-10))  # explained variance

    return np.array(feats, dtype=np.float32)


def extract_all_features(data, fs=FS):
    """Комбинация всех типов признаков."""
    f1 = extract_spectral_features(data, fs)
    f2 = extract_temporal_features(data, fs)
    f3 = extract_connectivity_features(data, fs)
    return np.concatenate([f1, f2, f3])


# 
#  WITHIN-SUBJECT NORMALIZATION
# 

def within_subject_normalize(X, subject_ids):
    """
    Для каждого субъекта: вычесть среднее его файлов.
    Убирает межсубъектную вариативность.
    Оставляет только ВНУТРИСУБЪЕКТНУЮ разницу rest↔arithmetic.

    ⚠ Не использует метки — только subject_id.
    """
    X_norm = X.copy()
    for sid in np.unique(subject_ids):
        mask = subject_ids == sid
        subj_mean = X[mask].mean(axis=0)
        X_norm[mask] -= subj_mean
    return X_norm


# 
#  BASELINES — SANITY CHECKS
# 

def sanity_check(data_dir=PREPARED_DIR):
    """
    Простейший классификатор: для каждого субъекта —
    файл с большей альфой на P3/P4/O1/O2/Pz = REST.
    Без ML, без обучения — чистая нейрофизиология.
    """
    manifest = pd.read_csv(os.path.join(data_dir, "manifest.csv"))
    posterior = [12, 13, 14, 15, 18]  # P3, P4, O1, O2, Pz

    subjects = manifest["subject_id"].unique()
    correct = 0
    total = 0
    details = []

    for sid in subjects:
        subj_files = manifest[manifest["subject_id"] == sid]
        alpha_vals = {}
        for _, row in subj_files.iterrows():
            data = pd.read_csv(
                os.path.join(data_dir, row["filename"]),
                header=None, dtype=np.float32,
            ).values
            freqs, psd = compute_psd(data)
            alpha = band_power(psd, freqs, 8, 13)[posterior].mean()
            alpha_vals[row["state"]] = alpha

        states = list(alpha_vals.keys())
        rest_key  = [s for s in states if "rest" in s.lower()][0]
        arith_key = [s for s in states if s != rest_key][0]

        # Предсказание: больше альфы = rest
        pred_correct = alpha_vals[rest_key] > alpha_vals[arith_key]
        correct += 2 if pred_correct else 0
        total += 2
        mark = "✓" if pred_correct else "✗"
        details.append(
            f"  s{sid:02d}: rest_α={alpha_vals[rest_key]:6.2f}  "
            f"arith_α={alpha_vals[arith_key]:6.2f}  {mark}"
        )

    acc = correct / total
    print("=" * 60)
    print("  SANITY CHECK: posterior alpha → threshold classifier")
    print("=" * 60)
    for d in details:
        print(d)
    print(f"\n  Accuracy: {acc:.4f} ({correct}/{total})")
    print(f"  (subjects correct: {correct//2}/{total//2})")
    print("=" * 60 + "\n")

    return acc


# 
#  MAIN CLASSIFICATION PIPELINE
# 

def load_all_features(data_dir=PREPARED_DIR):
    """Extract features for all files."""
    manifest = pd.read_csv(os.path.join(data_dir, "manifest.csv"))

    X, y, subjects = [], [], []
    for _, row in manifest.iterrows():
        fpath = os.path.join(data_dir, row["filename"])
        data = pd.read_csv(fpath, header=None, dtype=np.float32).values

        feats = extract_all_features(data)
        X.append(feats)
        y.append(int(row["label"]))
        subjects.append(int(row["subject_id"]))

        print(f"  {row['filename']:20s}  {feats.shape[0]} features")

    X = np.array(X)
    y = np.array(y)
    subjects = np.array(subjects)

    print(f"\nTotal: {X.shape[0]} files × {X.shape[1]} features")
    print(f"  NaN: {np.isnan(X).sum()}, Inf: {np.isinf(X).sum()}")

    # Clean
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    return X, y, subjects


def run_classification(data_dir=PREPARED_DIR):
    """Full classification pipeline with LOSO CV."""
    print("\n" + "=" * 60)
    print("  EXTRACTING FEATURES")
    print("=" * 60)
    X_raw, y, subjects = load_all_features(data_dir)

    # ---- Within-subject normalization ----
    X_wsn = within_subject_normalize(X_raw, subjects)

    # ---- Combined: raw + wsn ----
    X_combined = np.hstack([X_raw, X_wsn])

    feature_sets = {
        "Raw features":          X_raw,
        "Within-subj norm":      X_wsn,
        "Combined (raw + wsn)":  X_combined,
    }

    logo = LeaveOneGroupOut()

    classifiers = {
        "LDA": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearDiscriminantAnalysis()),
        ]),
        "LogReg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
        ]),
        "SVM-RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("select", SelectKBest(mutual_info_classif, k="all")),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale")),
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.8, random_state=42,
            )),
        ]),
        "RF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=500, max_depth=6, random_state=42,
            )),
        ]),
    }

    print("\n" + "=" * 60)
    print("  LEAVE-ONE-SUBJECT-OUT CROSS-VALIDATION")
    print("=" * 60)

    all_results = []

    for fs_name, X in feature_sets.items():
        print(f"\n{'─' * 55}")
        print(f"  Feature set: {fs_name}  (dim={X.shape[1]})")
        print(f"{'─' * 55}")

        for clf_name, clf in classifiers.items():
            try:
                preds = cross_val_predict(clf, X, y, groups=subjects, cv=logo)
                acc = accuracy_score(y, preds)
                all_results.append((fs_name, clf_name, acc, preds))
                print(f"    {clf_name:12s}  acc = {acc:.4f}")
            except Exception as e:
                print(f"    {clf_name:12s}  ERROR: {e}")

    # ---- Best result ----
    all_results.sort(key=lambda x: x[2], reverse=True)
    best_fs, best_clf, best_acc, best_preds = all_results[0]

    print(f"\n{'=' * 60}")
    print(f"  ★ BEST: {best_clf} + {best_fs} = {best_acc:.4f}")
    print(f"{'=' * 60}\n")
    print(classification_report(
        y, best_preds, target_names=["Rest", "Arithmetic"], digits=4,
    ))

    # ---- Per-subject results ----
    print("Per-subject predictions (best model):")
    for sid in np.unique(subjects):
        mask = subjects == sid
        subj_preds = best_preds[mask]
        subj_true  = y[mask]
        ok = "✓" if np.array_equal(subj_preds, subj_true) else "✗"
        print(f"  Subject {sid:02d}: true={subj_true} pred={subj_preds} {ok}")

    # ---- Summary plot ----
    plot_results(all_results)

    return all_results


def plot_results(all_results, path="classification_results.png"):
    """Bar chart of all model/feature combinations."""
    labels = [f"{r[1]}\n{r[0][:10]}" for r in all_results[:15]]
    accs   = [r[2] for r in all_results[:15]]

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = ["#4CAF50" if a > 0.8 else "#FF9800" if a > 0.7 else "#F44336"
              for a in accs]
    bars = ax.bar(range(len(accs)), accs, color=colors, edgecolor="k", linewidth=0.5)
    ax.set_xticks(range(len(accs)))
    ax.set_xticklabels(labels, fontsize=8, rotation=45, ha="right")
    ax.set_ylabel("Accuracy (LOSO CV)")
    ax.set_title("All model × feature set combinations")
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="chance")
    ax.axhline(0.8, color="green", linestyle="--", alpha=0.5, label="80%")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim([0.4, 1.05])

    for bar, a in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{a:.2f}", ha="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] {path}")

if __name__ == "__main__":

    # 0. Sanity check — работает ли простой threshold?
    sanity_check()

    # 1. Full pipeline
    results = run_classification()
