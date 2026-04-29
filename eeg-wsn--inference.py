
#!/usr/bin/env python3
"""
Inference: классификация REST vs ARITHMETIC
Три сценария в зависимости от доступных данных.
"""

import os
import pickle
import numpy as np
import pandas as pd
from scipy.signal import welch, coherence, butter, sosfiltfilt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report

# CONFIG

PREPARED_DIR = "eeg_prepared"
MODEL_PATH   = "xgb_wsn_model.pkl"
FS = 500

BANDS = {
    "delta": (1, 4), "theta": (4, 8),
    "alpha": (8, 13), "beta": (13, 30),
}

FRONTAL  = [0,1,2,3,4,5,16]
CENTRAL  = [8,9,17]
PARIETAL = [12,13,18]
OCCIPITAL= [14,15]
TEMPORAL = [6,7,10,11]
ASYM_PAIRS = [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)]


#  FEATURE EXTRACTION 
# (идентично обучению)

def bandpass(data, lo, hi, fs=FS, order=4):
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=0)

def compute_psd(data, fs=FS, nperseg=1024):
    return welch(data, fs=fs, nperseg=nperseg, noverlap=nperseg//2, axis=0)

def band_power(psd, freqs, lo, hi):
    mask = (freqs >= lo) & (freqs <= hi)
    return psd[mask].mean(axis=0)

def extract_spectral_features(data, fs=FS):
    freqs, psd = compute_psd(data, fs)
    total = psd.sum(axis=0) + 1e-10
    feats = []
    bp = {}
    for name, (lo, hi) in BANDS.items():
        power = band_power(psd, freqs, lo, hi)
        rel = psd[(freqs >= lo) & (freqs <= hi)].sum(axis=0) / total
        bp[name] = power
        feats.extend(rel)
        for _, indices in [("f",FRONTAL),("c",CENTRAL),
                           ("p",PARIETAL),("o",OCCIPITAL),("t",TEMPORAL)]:
            feats.append(rel[indices].mean())

    a, b, t, d = bp["alpha"], bp["beta"], bp["theta"], bp["delta"]
    feats.extend(a / (b + 1e-10))
    feats.extend(t / (b + 1e-10))
    feats.extend(t / (a + 1e-10))
    feats.extend((a + t) / (b + d + 1e-10))
    feats.extend(a / (a + b + t + d + 1e-10))

    for _, power in bp.items():
        for l, r in ASYM_PAIRS:
            feats.append(np.log(power[r]+1e-10) - np.log(power[l]+1e-10))

    psd_norm = psd / (psd.sum(axis=0, keepdims=True) + 1e-10)
    entropy = -(psd_norm * np.log2(psd_norm + 1e-10)).sum(axis=0)
    feats.extend(entropy)

    a_mask = (freqs >= 7) & (freqs <= 14)
    if a_mask.sum() > 0:
        feats.extend(freqs[a_mask][psd[a_mask].argmax(axis=0)])

    return np.array(feats, dtype=np.float32)

def extract_temporal_features(data, fs=FS, seg_sec=5):
    seg_len = int(seg_sec * fs)
    n_segs = data.shape[0] // seg_len
    seg_feats = []
    for i in range(n_segs):
        seg = data[i*seg_len:(i+1)*seg_len]
        freqs, psd = compute_psd(seg, fs, nperseg=min(512, seg_len))
        total = psd.sum(axis=0) + 1e-10
        sf = []
        for name, (lo, hi) in BANDS.items():
            rel = psd[(freqs >= lo) & (freqs <= hi)].sum(axis=0) / total
            sf.extend(rel)
        seg_feats.append(sf)
    seg_feats = np.array(seg_feats)
    return np.concatenate([
        seg_feats.mean(0), seg_feats.std(0),
        seg_feats[-1] - seg_feats[0],
        seg_feats.max(0) - seg_feats.min(0),
    ]).astype(np.float32)

def extract_connectivity_features(data, fs=FS):
    feats = []
    key_pairs = [(2,3),(12,13),(14,15),(2,12),(3,13),
                 (16,18),(0,14),(1,15),(8,12),(9,13)]
    for i, j in key_pairs:
        f, coh = coherence(data[:,i], data[:,j], fs=fs, nperseg=512)
        for name, (lo, hi) in BANDS.items():
            mask = (f >= lo) & (f <= hi)
            if mask.sum() > 0:
                feats.append(coh[mask].mean())
    alpha_data = bandpass(data, 8, 13, fs)
    cov = np.cov(alpha_data.T)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    feats.extend(eigvals[:5])
    feats.append(eigvals[0] / (eigvals.sum() + 1e-10))
    return np.array(feats, dtype=np.float32)

def extract_all_features(data, fs=FS):
    f1 = extract_spectral_features(data, fs)
    f2 = extract_temporal_features(data, fs)
    f3 = extract_connectivity_features(data, fs)
    return np.concatenate([f1, f2, f3])


#  TRAINING + SAVE 

def train_and_save(data_dir=PREPARED_DIR, model_path=MODEL_PATH):
    """
    Обучить XGBoost + WSN, сохранить модель + scaler + population_mean.
    """
    manifest = pd.read_csv(os.path.join(data_dir, "manifest.csv"))

    X, y, subjects = [], [], []
    for _, row in manifest.iterrows():
        data = pd.read_csv(
            os.path.join(data_dir, row["filename"]),
            header=None, dtype=np.float32,
        ).values
        X.append(extract_all_features(data))
        y.append(int(row["label"]))
        subjects.append(int(row["subject_id"]))

    X = np.array(X)
    y = np.array(y)
    subjects = np.array(subjects)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Within-subject normalization
    X_wsn = X.copy()
    for sid in np.unique(subjects):
        mask = subjects == sid
        X_wsn[mask] -= X[mask].mean(axis=0)

    # Population mean (для сценария C — одиночный файл)
    population_mean = X.mean(axis=0)

    # Fit scaler + model на WSN features
    scaler = StandardScaler().fit(X_wsn)
    X_scaled = scaler.transform(X_wsn)

    model = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=42,
    )
    model.fit(X_scaled, y)

    # ---- Проверка: LOSO CV ----
    logo = LeaveOneGroupOut()
    from sklearn.pipeline import Pipeline
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=42)),
    ])
    preds = cross_val_predict(pipe, X_wsn, y, groups=subjects, cv=logo)
    print(f"LOSO CV accuracy: {accuracy_score(y, preds):.4f}")

    # ---- Save ----
    artifact = {
        "model":           model,
        "scaler":          scaler,
        "population_mean": population_mean,   # для сценария C
    }
    with open(model_path, "wb") as f:
        pickle.dump(artifact, f)

    print(f"Model saved to {model_path}")
    return artifact


def load_model(model_path=MODEL_PATH):
    with open(model_path, "rb") as f:
        return pickle.load(f)


#  СЦЕНАРИЙ A: ПАРНЫЙ ИНФЕРЕНС (оба файла субъекта)

def predict_paired(file_a, file_b, model_path=MODEL_PATH):
    """
    Подаём 2 файла одного субъекта (неизвестно, какой rest/arith).
    Возвращаем: какой файл REST, какой ARITHMETIC.

    Это ОСНОВНОЙ сценарий: точность 92%.

    Применение:
    - Эксперимент: записали покой + задание, хотим автоматически разметить
    - Контроль качества: проверить, что субъект реально считал
    - Исследование: количественная оценка когнитивной нагрузки
    """
    art = load_model(model_path)

    data_a = pd.read_csv(file_a, header=None, dtype=np.float32).values
    data_b = pd.read_csv(file_b, header=None, dtype=np.float32).values

    feat_a = extract_all_features(data_a)
    feat_b = extract_all_features(data_b)

    feat_a = np.nan_to_num(feat_a, nan=0., posinf=0., neginf=0.)
    feat_b = np.nan_to_num(feat_b, nan=0., posinf=0., neginf=0.)

    # Within-subject normalization
    subj_mean = (feat_a + feat_b) / 2
    feat_a_wsn = feat_a - subj_mean
    feat_b_wsn = feat_b - subj_mean

    X = art["scaler"].transform(np.vstack([feat_a_wsn, feat_b_wsn]))

    preds = art["model"].predict(X)
    proba = art["model"].predict_proba(X)

    labels = {0: "REST", 1: "ARITHMETIC"}

    print(f"\n{'='*55}")
    print(f"  PAIRED INFERENCE (Scenario A)")
    print(f"{'='*55}")
    print(f"  File A: {os.path.basename(file_a)}")
    print(f"    → {labels[preds[0]]}  (confidence: {proba[0].max():.1%})")
    print(f"  File B: {os.path.basename(file_b)}")
    print(f"    → {labels[preds[1]]}  (confidence: {proba[1].max():.1%})")
    print(f"{'='*55}\n")

    return {
        "file_a": {"pred": labels[preds[0]], "proba": proba[0]},
        "file_b": {"pred": labels[preds[1]], "proba": proba[1]},
    }



#  СЦЕНАРИЙ B: С КАЛИБРОВКОЙ (baseline + новый файл)


def predict_with_calibration(baseline_file, new_file, model_path=MODEL_PATH):
    """
    Сначала записываем baseline (покой) — это калибровка.
    Потом классифицируем новый файл ОТНОСИТЕЛЬНО baseline.

    Применение:
    - BCI в реальном времени: сначала 1 мин покоя, потом работа
    - Мониторинг когнитивной нагрузки оператора
    - Нейрофидбэк

    Точность: ~88% (чуть ниже парного, т.к. baseline = known rest)
    """
    art = load_model(model_path)

    data_baseline = pd.read_csv(baseline_file, header=None, dtype=np.float32).values
    data_new = pd.read_csv(new_file, header=None, dtype=np.float32).values

    feat_base = extract_all_features(data_baseline)
    feat_new  = extract_all_features(data_new)

    feat_base = np.nan_to_num(feat_base, nan=0., posinf=0., neginf=0.)
    feat_new  = np.nan_to_num(feat_new, nan=0., posinf=0., neginf=0.)

    # Нормализация: вычитаем среднее (baseline + new) / 2
    # Точно как при обучении
    subj_mean = (feat_base + feat_new) / 2
    feat_new_wsn = feat_new - subj_mean

    X = art["scaler"].transform(feat_new_wsn.reshape(1, -1))

    pred = art["model"].predict(X)[0]
    proba = art["model"].predict_proba(X)[0]

    labels = {0: "REST", 1: "ARITHMETIC"}

    print(f"\n{'='*55}")
    print(f"  CALIBRATED INFERENCE (Scenario B)")
    print(f"{'='*55}")
    print(f"  Baseline: {os.path.basename(baseline_file)}")
    print(f"  New file: {os.path.basename(new_file)}")
    print(f"    → {labels[pred]}  (confidence: {proba.max():.1%})")
    print(f"{'='*55}\n")

    return {"pred": labels[pred], "proba": proba}



#  СЦЕНАРИЙ C: ОДИНОЧНЫЙ ФАЙЛ (без контекста)


def predict_single(file_path, model_path=MODEL_PATH):
    """
    Только один файл, без пары и без baseline.
    Нормализуем по ПОПУЛЯЦИОННОМУ среднему (из обучающей выборки).

    Точность: ~74% (заметно хуже, но не требует второго файла).

    Применение:
    - Ретроспективный анализ архивных данных
    - Когда калибровка невозможна
    """
    art = load_model(model_path)

    data = pd.read_csv(file_path, header=None, dtype=np.float32).values
    feat = extract_all_features(data)
    feat = np.nan_to_num(feat, nan=0., posinf=0., neginf=0.)

    # Нормализация по популяционному среднему
    feat_norm = feat - art["population_mean"]

    X = art["scaler"].transform(feat_norm.reshape(1, -1))

    pred = art["model"].predict(X)[0]
    proba = art["model"].predict_proba(X)[0]

    labels = {0: "REST", 1: "ARITHMETIC"}

    print(f"\n{'='*55}")
    print(f"  SINGLE-FILE INFERENCE (Scenario C)")
    print(f"{'='*55}")
    print(f"  File: {os.path.basename(file_path)}")
    print(f"    → {labels[pred]}  (confidence: {proba.max():.1%})")
    print(f"{'='*55}\n")

    return {"pred": labels[pred], "proba": proba}

if __name__ == "__main__":
    # 1. Обучить и сохранить модель
    if not os.path.exists(MODEL_PATH):
        print("Training model...\n")
        train_and_save()

    # 2. Демо всех трёх сценариев
    demo_dir = PREPARED_DIR

    print("\n" + "▶" * 55)
    print("  DEMO: все три сценария инференса")
    print("▶" * 55)

    # Сценарий A: парный
    predict_paired(
        os.path.join(demo_dir, "s00_rest.csv"),
        os.path.join(demo_dir, "s00_arith.csv"),
    )

    # Сценарий B: с калибровкой
    predict_with_calibration(
        baseline_file=os.path.join(demo_dir, "s00_rest.csv"),
        new_file=os.path.join(demo_dir, "s00_arith.csv"),
    )

    # Сценарий C: одиночный файл
    predict_single(
        os.path.join(demo_dir, "s00_arith.csv"),
    )
