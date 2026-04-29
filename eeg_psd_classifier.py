#!/usr/bin/env python3
"""
Spectral EEG Classification Pipeline
======================================
1) Диагностика — есть ли разница в спектре между REST и ARITHMETIC
2) File-level spectral features + XGBoost/SVM (LOSO CV) — gold standard
3) PSD-CNN — deep learning на спектральных представлениях
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import ttest_ind

from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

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

CHANNEL_NAMES = [
    "Fp1","Fp2","F3","F4","F7","F8","T3","T4",
    "C3","C4","T5","T6","P3","P4","O1","O2","Fz","Cz","Pz",
]

# Пары left-right для асимметрии
ASYM_PAIRS = [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)]


# 
#  PART 1: ДИАГНОСТИКА — ПРОВЕРИТЬ, ЧТО МЕТКИ ВЕРНЫ
# 

def diagnostic(data_dir=PREPARED_DIR):
    """
    Сравнить альфа/бета/тета мощность между REST и ARITHMETIC.
    Если p < 0.05 для alpha — метки корректны.
    Если p > 0.05 — проблема в данных или метках.
    """
    manifest = pd.read_csv(os.path.join(data_dir, "manifest.csv"))

    results = {
        "rest":  {"alpha": [], "beta": [], "theta": []},
        "arith": {"alpha": [], "beta": [], "theta": []},
    }

    print("\nPer-file spectral profile:")
    print("-" * 70)
    for _, row in manifest.iterrows():
        data = pd.read_csv(
            os.path.join(data_dir, row["filename"]),
            header=None, dtype=np.float32,
        ).values
        freqs, psd = welch(data, fs=FS, nperseg=1024, axis=0)

        for band in ["alpha", "beta", "theta"]:
            lo, hi = BANDS[band]
            mask = (freqs >= lo) & (freqs <= hi)
            power = psd[mask].mean()
            results[row["state"]][band].append(power)

        a = psd[(freqs >= 8) & (freqs <= 13)].mean()
        b = psd[(freqs >= 13) & (freqs <= 30)].mean()
        print(f"  {row['filename']:20s}  α={a:7.3f}  β={b:7.3f}  "
              f"α/β={a/(b+1e-10):5.2f}  [{row['state']}]")

    print("\n" + "=" * 60)
    print("  T-TEST: REST vs ARITHMETIC")
    print("=" * 60)

    ok = True
    for band in ["alpha", "beta", "theta"]:
        r = np.array(results["rest"][band])
        a = np.array(results["arith"][band])
        t, p = ttest_ind(r, a)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        print(f"  {band:6s}: REST {r.mean():.4f}±{r.std():.4f}  "
              f"ARITH {a.mean():.4f}±{a.std():.4f}  "
              f"t={t:+6.3f}  p={p:.4f}  {sig}")
        if band == "alpha" and p > 0.05:
            ok = False

    # Визуализация
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, band in enumerate(["alpha", "beta", "theta"]):
        ax = axes[i]
        r = results["rest"][band]
        a = results["arith"][band]
        bp = ax.boxplot([r, a], labels=["Rest", "Arith"], patch_artist=True)
        bp["boxes"][0].set_facecolor("#90CAF9")
        bp["boxes"][1].set_facecolor("#EF9A9A")
        ax.set_title(f"{band.capitalize()} Band Power")
        ax.grid(alpha=0.3)
    fig.suptitle("Spectral Diagnostic: REST vs ARITHMETIC", fontsize=14)
    fig.tight_layout()
    fig.savefig("diagnostic_spectral.png", dpi=150)
    plt.close(fig)
    print(f"\n[plot] diagnostic_spectral.png")

    if not ok:
        print("\n⚠  Alpha power NOT significantly different!")
        print("   Possible issues:")
        print("   - Wrong _1/_2 label mapping in EDF conversion")
        print("   - Channel mapping errors during EDF→CSV")
        print("   - Data already too heavily filtered")
    else:
        print("\n✓ Alpha suppression confirmed — labels are correct")

    return ok


# 
#  PART 2: СПЕКТРАЛЬНЫЕ ПРИЗНАКИ
# 

def extract_file_features(data, fs=FS):
    """
    ~250 спектральных признаков из одного 60-секундного файла.

    - Absolute band power per channel       (4 bands × 19 ch = 76)
    - Relative band power per channel       (4 × 19 = 76)
    - Band ratios per channel               (4 ratios × 19 = 76)
    - Hemispheric asymmetry per band        (4 × 8 pairs = 32)
    - Global stats per band                 (4 × 3 = 12)
    - Spectral entropy per channel          (19)
    - Peak alpha frequency per channel      (19)
    """
    freqs, psd = welch(data, fs=fs, nperseg=1024, noverlap=512, axis=0)
    total_power = psd.sum(axis=0) + 1e-10

    feats = []
    bp_dict = {}

    # Band powers
    for name, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs <= hi)
        bp = psd[mask].mean(axis=0)                     # (19,)
        rp = psd[mask].sum(axis=0) / total_power        # (19,)
        bp_dict[name] = bp
        feats.extend(bp)     # absolute
        feats.extend(rp)     # relative

    # Ratios
    a, b, t, d = bp_dict["alpha"], bp_dict["beta"], bp_dict["theta"], bp_dict["delta"]
    feats.extend(a / (b + 1e-10))                       # alpha/beta
    feats.extend(t / (b + 1e-10))                       # theta/beta (engagement)
    feats.extend(t / (a + 1e-10))                       # theta/alpha (task load)
    feats.extend((t + a) / (b + d + 1e-10))             # (theta+alpha)/(beta+delta)

    # Hemispheric asymmetry (log-ratio)
    for name, bp in bp_dict.items():
        for l, r in ASYM_PAIRS:
            feats.append(np.log(bp[r] + 1e-10) - np.log(bp[l] + 1e-10))

    # Global stats
    for name, bp in bp_dict.items():
        feats.extend([bp.mean(), bp.std(), np.median(bp)])

    # Spectral entropy
    psd_norm = psd / (psd.sum(axis=0, keepdims=True) + 1e-10)
    entropy = -(psd_norm * np.log2(psd_norm + 1e-10)).sum(axis=0)
    feats.extend(entropy)

    # Peak alpha frequency
    a_mask = (freqs >= 7) & (freqs <= 14)
    peak_f = freqs[a_mask][psd[a_mask].argmax(axis=0)]
    feats.extend(peak_f)

    return np.array(feats, dtype=np.float32)


# 
#  PART 3: CLASSICAL ML (file-level, LOSO)
# 

def train_classical_ml(data_dir=PREPARED_DIR):
    """
    Gold standard: spectral features + ML.
    Leave-One-Subject-Out cross-validation (самая честная оценка).
    """
    manifest = pd.read_csv(os.path.join(data_dir, "manifest.csv"))

    X, y, groups = [], [], []
    for _, row in manifest.iterrows():
        data = pd.read_csv(
            os.path.join(data_dir, row["filename"]),
            header=None, dtype=np.float32,
        ).values
        X.append(extract_file_features(data))
        y.append(int(row["label"]))
        groups.append(int(row["subject_id"]))

    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)

    print(f"Features: {X.shape[0]} files × {X.shape[1]} features")
    print(f"Classes:  rest={sum(y==0)}, arith={sum(y==1)}\n")

    logo = LeaveOneGroupOut()

    classifiers = {
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=42,
            )),
        ]),
        "SVM-RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale")),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=500, max_depth=8, random_state=42,
            )),
        ]),
    }

    print("=" * 60)
    print("  LEAVE-ONE-SUBJECT-OUT CROSS-VALIDATION")
    print("=" * 60)

    best_name, best_acc = None, 0
    for name, clf in classifiers.items():
        preds = cross_val_predict(clf, X, y, groups=groups, cv=logo)
        acc = accuracy_score(y, preds)
        print(f"\n{'─'*50}")
        print(f"  {name}: accuracy = {acc:.4f}")
        print(f"{'─'*50}")
        print(classification_report(
            y, preds, target_names=["Rest", "Arithmetic"], digits=4,
        ))
        if acc > best_acc:
            best_acc, best_name = acc, name

    print(f"\n★ Best: {best_name} = {best_acc:.4f}\n")
    return X, y, groups


# 
#  PART 4: PSD-CNN (deep learning на спектре)
# 

class PSDDataset(Dataset):
    """
    Вместо сырого сигнала → PSD «изображения».
    Длинное окно (2048 = 4с) → Welch PSD → log → normalize.
    Выход: (1, 19, n_freq_bins)
    """

    def __init__(self, data_dir, manifest_df, window_size=2048,
                 stride=512, fs=FS, global_stats=None):
        raw_list, lbl_list = [], []
        for _, row in manifest_df.iterrows():
            data = pd.read_csv(
                os.path.join(data_dir, row["filename"]),
                header=None, dtype=np.float32,
            ).values
            raw_list.append(data)
            lbl_list.append(int(row["label"]))

        all_psds, self.labels, self.file_ids = [], [], []

        for fi, (arr, lbl) in enumerate(zip(raw_list, lbl_list)):
            T = arr.shape[0]
            for s in range(0, T - window_size + 1, stride):
                seg = arr[s : s + window_size]
                freqs, psd = welch(seg, fs=fs, nperseg=512, noverlap=256, axis=0)
                mask = (freqs >= 1) & (freqs <= 30)
                psd_crop = psd[mask].T          # (19, n_freq)
                all_psds.append(psd_crop)
                self.labels.append(lbl)
                self.file_ids.append(fi)

        all_psds = np.array(all_psds, dtype=np.float32)
        all_psds = np.log1p(all_psds)           # log-transform

        if global_stats:
            self.mean, self.std = global_stats
        else:
            self.mean = all_psds.mean(axis=0)
            self.std  = all_psds.std(axis=0) + 1e-8

        self.psd_maps = (all_psds - self.mean) / self.std
        self.labels   = np.array(self.labels, dtype=np.int64)
        self.n_freq   = self.psd_maps.shape[2]

        n0 = (self.labels == 0).sum()
        n1 = (self.labels == 1).sum()
        print(f"  PSDDataset: {len(self.psd_maps)} windows "
              f"(rest={n0}, arith={n1}), freq_bins={self.n_freq}")

    def get_stats(self):
        return (self.mean, self.std)

    def __len__(self):
        return len(self.psd_maps)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.psd_maps[idx]).unsqueeze(0),  # (1,19,F)
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class PSDCNN(nn.Module):
    """
    CNN на PSD-изображениях (1, 19, n_freq).

    Spatial conv (19→1) учит межканальные паттерны
    в частотном домене — именно то, что нужно для
    обнаружения alpha suppression.
    """

    def __init__(self, n_ch=19, n_freq=60, n_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            # (1, 19, F) → (32, 19, F)
            nn.Conv2d(1, 32, (3, 5), padding=(1, 2)),
            nn.BatchNorm2d(32), nn.ELU(),

            # (32, 19, F) → (64, 1, F) — spatial collapse
            nn.Conv2d(32, 64, (n_ch, 1)),
            nn.BatchNorm2d(64), nn.ELU(), nn.Dropout2d(0.3),

            # (64, 1, F) → (128, 1, F//2)
            nn.Conv2d(64, 128, (1, 5), stride=(1, 2), padding=(0, 2)),
            nn.BatchNorm2d(128), nn.ELU(), nn.Dropout2d(0.3),

            # (128, 1, F//2) → (64, 1, F//4)
            nn.Conv2d(128, 64, (1, 3), stride=(1, 2), padding=(0, 1)),
            nn.BatchNorm2d(64), nn.ELU(),

            nn.AdaptiveAvgPool2d((1, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4, 64),
            nn.BatchNorm1d(64), nn.ELU(), nn.Dropout(0.4),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def train_psd_cnn(data_dir=PREPARED_DIR, window=2048, stride=512,
                  epochs=50, bs=64, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    manifest = pd.read_csv(os.path.join(data_dir, "manifest.csv"))
    subjects = manifest["subject_id"].unique()
    tr_s, va_s = train_test_split(subjects, test_size=0.2, random_state=42)

    tr_m = manifest[manifest["subject_id"].isin(tr_s)]
    va_m = manifest[manifest["subject_id"].isin(va_s)]

    print(f"Train subjects: {sorted(tr_s)}")
    print(f"Val   subjects: {sorted(va_s)}\n")

    tr_ds = PSDDataset(data_dir, tr_m, window, stride)
    va_ds = PSDDataset(data_dir, va_m, window, stride * 2,
                       global_stats=tr_ds.get_stats())

    tr_dl = DataLoader(tr_ds, bs, shuffle=True, num_workers=4,
                       pin_memory=True, drop_last=True)
    va_dl = DataLoader(va_ds, bs, shuffle=False, num_workers=4,
                       pin_memory=True)

    model = PSDCNN(n_freq=tr_ds.n_freq).to(device)
    print(f"PSD-CNN params: {sum(p.numel() for p in model.parameters()):,}\n")

    n0 = (tr_ds.labels == 0).sum()
    n1 = (tr_ds.labels == 1).sum()
    w = torch.tensor([n1, n0], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=(w / w.sum()).to(device))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    H = {"tl": [], "vl": [], "ta": [], "va": []}
    best = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        rl = rc = rn = 0
        for X, y in tqdm(tr_dl, desc=f"Ep {ep}/{epochs}", leave=False):
            X, y = X.to(device), y.to(device)
            o = model(X)
            loss = crit(o, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            rl += loss.item() * X.size(0)
            rc += (o.argmax(1) == y).sum().item()
            rn += X.size(0)

        model.eval()
        vl = vc = vn = 0
        yp, yt = [], []
        with torch.no_grad():
            for X, y in va_dl:
                X, y = X.to(device), y.to(device)
                o = model(X)
                vl += crit(o, y).item() * X.size(0)
                p = o.argmax(1)
                vc += (p == y).sum().item()
                vn += X.size(0)
                yp.extend(p.cpu().numpy())
                yt.extend(y.cpu().numpy())

        ta, va_ = rc / rn, vc / vn
        sched.step()
        H["tl"].append(rl/rn); H["vl"].append(vl/vn)
        H["ta"].append(ta);    H["va"].append(va_)

        tag = ""
        if va_ > best:
            best = va_
            torch.save(model.state_dict(), "psd_cnn_best.pt")
            tag = " ✓"
        print(f"  Ep {ep:3d} │ T {rl/rn:.4f}/{ta:.4f} │ V {vl/vn:.4f}/{va_:.4f}{tag}")

    print(f"\nBest val accuracy: {best:.4f}\n")
    print(classification_report(yt, yp, target_names=["Rest", "Arithmetic"]))

    # Curves
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    a1.plot(H["tl"], label="Train"); a1.plot(H["vl"], label="Val")
    a1.set(xlabel="Epoch", ylabel="Loss", title="PSD-CNN Loss")
    a1.legend(); a1.grid(alpha=.3)
    a2.plot(H["ta"], label="Train"); a2.plot(H["va"], label="Val")
    a2.set(xlabel="Epoch", ylabel="Acc", title="PSD-CNN Accuracy", ylim=[.4, 1.02])
    a2.legend(); a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("psd_cnn_curves.png", dpi=150); plt.close(fig)
    print("[plot] psd_cnn_curves.png")


# 
#  MAIN
# 

if __name__ == "__main__":

    mpath = os.path.join(PREPARED_DIR, "manifest.csv")
    mf = pd.read_csv(mpath)
    mf["state"] = mf["state"].replace({"arithmetic": "arith"})
    mf.to_csv(mpath, index=False)
    print(f"✓ Manifest normalized: {mf['state'].unique()}")

    print("\n" + "=" * 60)
    print("  STEP 1: DIAGNOSTIC — spectral differences")
    print("=" * 60)
    labels_ok = diagnostic()

    print("\n" + "=" * 60)
    print("  STEP 2: CLASSICAL ML — file-level, LOSO CV")
    print("=" * 60)
    train_classical_ml()

    print("\n" + "=" * 60)
    print("  STEP 3: PSD-CNN — window-level deep learning")
    print("=" * 60)
    train_psd_cnn()

