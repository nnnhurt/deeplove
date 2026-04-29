# ══════════════════════════════════════════════════════
#  СЦЕНАРИЙ D: SLIDING WINDOW (для визуализации на фронте)
# ══════════════════════════════════════════════════════

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def predict_sliding_window(
    reference_file,
    target_file,
    window_sec=20,
    stride_sec=1,
    fs=FS,
    model_path=MODEL_PATH,
    smooth=3,
    save_json=None,
    save_plot=None,
):
    """
    Скользящее окно по target_file, для каждой позиции:
      1. Извлечь фичи окна
      2. Нормализовать относительно reference (baseline)
      3. Получить proba REST / ARITHMETIC

    Returns:
        dict с timeline для визуализации на фронте

    Parameters:
        reference_file : CSV с baseline (обычно rest) — одна запись
        target_file    : CSV для анализа — окно скользит по нему
        window_sec     : длина окна в секундах (>= 15с для корректной работы
                          temporal features с 5с сегментами)
        stride_sec     : шаг окна
        smooth         : размер окна скользящего среднего для сглаживания
                          предсказаний (0 = без сглаживания)
        save_json      : путь к JSON для фронтенда (опц.)
        save_plot      : путь к PNG графику (опц.)
    """
    art = load_model(model_path)

    # ---- Загрузка ----
    data_ref = pd.read_csv(reference_file, header=None, dtype=np.float32).values
    data_tgt = pd.read_csv(target_file,    header=None, dtype=np.float32).values

    # ---- Фичи reference — считаем ОДИН раз ----
    feat_ref = extract_all_features(data_ref, fs)
    feat_ref = np.nan_to_num(feat_ref, nan=0., posinf=0., neginf=0.)

    # ---- Параметры окна ----
    window_samples = int(window_sec * fs)
    stride_samples = int(stride_sec * fs)
    T = data_tgt.shape[0]

    if T < window_samples:
        raise ValueError(
            f"Target file too short: {T/fs:.1f}s < window {window_sec}s"
        )

    # ---- Скольжение ----
    timeline = []
    n_windows = (T - window_samples) // stride_samples + 1

    print(f"Sliding window inference:")
    print(f"  Window: {window_sec}s,  Stride: {stride_sec}s")
    print(f"  Target length: {T/fs:.1f}s  →  {n_windows} windows")

    labels = {0: "REST", 1: "ARITHMETIC"}

    for i in range(n_windows):
        start = i * stride_samples
        end   = start + window_samples
        window = data_tgt[start:end]

        # Фичи окна
        feat_win = extract_all_features(window, fs)
        feat_win = np.nan_to_num(feat_win, nan=0., posinf=0., neginf=0.)

        # WSN-нормализация (как при обучении)
        subj_mean     = (feat_win + feat_ref) / 2
        feat_win_wsn  = feat_win - subj_mean

        # Предсказание
        X = art["scaler"].transform(feat_win_wsn.reshape(1, -1))
        proba = art["model"].predict_proba(X)[0]
        pred  = int(art["model"].predict(X)[0])

        timeline.append({
            "idx":          i,
            "t_start":      start / fs,
            "t_end":        end / fs,
            "t_center":     (start + window_samples / 2) / fs,
            "p_rest":       float(proba[0]),
            "p_arith":      float(proba[1]),
            "pred":         labels[pred],
            "pred_int":     pred,
            "confidence":   float(proba.max()),
        })

    # ---- Сглаживание (moving average) ----
    if smooth and smooth > 1:
        p_arith_raw = np.array([t["p_arith"] for t in timeline])
        kernel = np.ones(smooth) / smooth
        p_arith_smooth = np.convolve(p_arith_raw, kernel, mode="same")
        for t, p_s in zip(timeline, p_arith_smooth):
            t["p_arith_smooth"] = float(p_s)
            t["p_rest_smooth"]  = float(1 - p_s)

    # ---- Итоговые метрики ----
    p_arith_vals = [t["p_arith"] for t in timeline]
    result = {
        "reference_file":   os.path.basename(reference_file),
        "target_file":      os.path.basename(target_file),
        "sample_rate":      fs,
        "window_sec":       window_sec,
        "stride_sec":       stride_sec,
        "smooth":           smooth,
        "n_windows":        len(timeline),
        "target_duration":  T / fs,
        "summary": {
            "mean_p_arith":     float(np.mean(p_arith_vals)),
            "median_p_arith":   float(np.median(p_arith_vals)),
            "max_p_arith":      float(np.max(p_arith_vals)),
            "min_p_arith":      float(np.min(p_arith_vals)),
            "fraction_arith":   float(np.mean(np.array(p_arith_vals) > 0.5)),
            "overall_verdict":  "ARITHMETIC" if np.mean(p_arith_vals) > 0.5 else "REST",
        },
        "timeline":         timeline,
    }

    # ---- Сохранить JSON ----
    if save_json:
        with open(save_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  → JSON: {save_json}")

    # ---- Визуализация ----
    if save_plot:
        plot_sliding(result, save_plot)
        print(f"  → PNG:  {save_plot}")

    # ---- Консольный вывод ----
    print(f"\n  Overall: {result['summary']['overall_verdict']}")
    print(f"  Mean P(arith) = {result['summary']['mean_p_arith']:.3f}")
    print(f"  Windows with P(arith) > 0.5: "
          f"{result['summary']['fraction_arith']:.1%}\n")

    return result


def plot_sliding(result, path):
    """Визуализация результатов скользящего окна."""
    timeline = result["timeline"]
    t       = np.array([s["t_center"]    for s in timeline])
    p_arith = np.array([s["p_arith"]     for s in timeline])

    has_smooth = "p_arith_smooth" in timeline[0]
    p_smooth = np.array([s["p_arith_smooth"] for s in timeline]) if has_smooth else None

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    # Панель 1: P(arith) во времени
    ax1.fill_between(t, 0, p_arith, where=p_arith >= 0.5,
                      color="#F44336", alpha=0.25, label="P(arith) ≥ 0.5")
    ax1.fill_between(t, p_arith, 1, where=p_arith < 0.5,
                      color="#2196F3", alpha=0.25, label="P(arith) < 0.5")
    ax1.plot(t, p_arith, color="#666", linewidth=1, alpha=0.6, label="Raw")
    if p_smooth is not None:
        ax1.plot(t, p_smooth, color="#000", linewidth=2,
                 label=f"Smoothed (w={result['smooth']})")

    ax1.axhline(0.5, color="red", linestyle="--", alpha=0.5)
    ax1.set_ylabel("P(ARITHMETIC)", fontsize=11)
    ax1.set_ylim([-0.02, 1.02])
    ax1.set_title(
        f"Sliding Window Inference | "
        f"target: {result['target_file']} | "
        f"ref: {result['reference_file']} | "
        f"win={result['window_sec']}s, stride={result['stride_sec']}s",
        fontsize=10,
    )
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(alpha=0.3)

    # Панель 2: бинарные предсказания
    preds = np.array([s["pred_int"] for s in timeline])
    colors = ["#2196F3" if p == 0 else "#F44336" for p in preds]
    ax2.bar(t, np.ones_like(t), width=result["stride_sec"],
             color=colors, edgecolor="none")
    ax2.set_xlabel("Time (seconds)", fontsize=11)
    ax2.set_ylabel("Class", fontsize=11)
    ax2.set_yticks([])
    ax2.set_xlim([0, result["target_duration"]])

    # Легенда для нижней панели
    from matplotlib.patches import Patch
    ax2.legend(handles=[
        Patch(facecolor="#2196F3", label="REST"),
        Patch(facecolor="#F44336", label="ARITHMETIC"),
    ], loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ══════════════════════════════════════════════════════
#  ДОБАВИТЬ В __main__
# ══════════════════════════════════════════════════════

if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        train_and_save()

    # ... предыдущие сценарии ...

    # ── Сценарий D: sliding window ──
    print("\n" + "▶" * 55)
    print("  DEMO: Sliding Window (для фронтенда)")
    print("▶" * 55)

    result = predict_sliding_window(
        reference_file=os.path.join(PREPARED_DIR, "s00_rest.csv"),
        target_file=   os.path.join(PREPARED_DIR, "s00_arith.csv"),
        window_sec=20,
        stride_sec=1,
        smooth=5,
        save_json="sliding_result.json",
        save_plot="sliding_result.png",
    )
