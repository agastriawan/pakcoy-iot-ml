"""Latih Random Forest kecil untuk ESP32 lalu ekspor ke C (PRD 1).

Contoh:
    python train_rf.py --data data/labeled/dataset_labeled.csv
    python train_rf.py --data data/labeled/dataset_labeled.csv --install   # salin .h ke firmware

Output (folder --out, default output/):
    metrics.json, metrics.md       accuracy, precision, recall, F1, CV 5-fold
    confusion_matrix.png           untuk BAB III
    feature_importance.png         untuk BAB III
    cv_results.csv                 hasil grid search
    model.joblib                   model scikit-learn
    model_rf.h                     kode C (micromlgen) untuk firmware
    test_vectors.h                 20 sampel uji + prediksi Python (uji kesamaan di ESP32)
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from micromlgen import port  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split  # noqa: E402

from common import (  # noqa: E402
    FEATURES,
    LABEL,
    MAX_DEPTH_GRID,
    MIN_SAMPLES_LEAF_GRID,
    N_ESTIMATORS_GRID,
    RANDOM_STATE,
    RANGES,
)

_PARENT = Path(__file__).resolve().parent.parent
FIRMWARE_INCLUDE = (
    _PARENT / "pakcoy-iot-firmware" / "firmware" / "include"
    if (_PARENT / "pakcoy-iot-firmware" / "firmware" / "include").exists()
    else _PARENT / "firmware" / "include"
)
MAX_HEADER_KB = 100


def load_dataset(path: Path, label_col: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [label_col] if c not in df.columns]
    if missing:
        raise SystemExit(f"Kolom tidak ada di {path}: {missing}")
    df = df.dropna(subset=FEATURES + [label_col])
    for col, (lo, hi) in RANGES.items():
        df = df[(df[col] >= lo) & (df[col] <= hi)]
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df[label_col].to_numpy(dtype=int)
    counts = np.bincount(y, minlength=2)
    if len(np.unique(y)) < 2 or counts.min() < 10:
        raise SystemExit(f"Data belum cukup: siram={counts[1]}, tidak={counts[0]}. "
                         "Butuh minimal 10 sampel per kelas untuk split 80/20 + CV 5-fold.")
    return df, X, y


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["No water (0)", "Water (1)"]).plot(
        ax=ax, cmap="Greens", colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_importance(model: RandomForestClassifier, path: Path) -> list[dict]:
    imp = model.feature_importances_
    order = np.argsort(imp)
    labels = {"soil": "Soil moisture (% FC)", "temp": "Air temperature (°C)",
              "hum": "Air humidity (%)", "hour": "Hour of day"}
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.barh([labels[FEATURES[i]] for i in order], imp[order], color="#3a7d44")
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_title("Random Forest feature importance")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return [{"feature": FEATURES[i], "importance": round(float(imp[i]), 4)} for i in np.argsort(-imp)]


def write_test_vectors(X: np.ndarray, y_py: np.ndarray, y_true: np.ndarray, path: Path) -> None:
    lines = [
        "#pragma once",
        "// Dibuat otomatis oleh ml/train_rf.py. Jangan diedit manual.",
        "// Urutan fitur: soil, temp, hum, hour",
        f"const int RF_TEST_N = {len(X)};",
        f"const float RF_TEST_X[{len(X)}][{X.shape[1]}] = {{",
    ]
    for row in X:
        lines.append("  {" + ", ".join(f"{float(v):.9g}" for v in row) + "},")
    lines.append("};")
    lines.append(f"const int RF_TEST_Y_PY[{len(X)}] = {{" + ", ".join(str(int(v)) for v in y_py) + "};")
    lines.append(f"const int RF_TEST_Y_TRUE[{len(X)}] = {{" + ", ".join(str(int(v)) for v in y_true) + "};")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pick_test_vectors(X_test: np.ndarray, y_test: np.ndarray, n: int = 20) -> np.ndarray:
    """Ambil n indeks dari test set, seimbang antar kelas bila memungkinkan."""
    rng = np.random.default_rng(RANDOM_STATE)
    idx = []
    for cls in (0, 1):
        cls_idx = np.flatnonzero(y_test == cls)
        take = min(len(cls_idx), n // 2)
        idx.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
    rest = np.setdiff1d(np.arange(len(y_test)), idx)
    if len(idx) < n and len(rest):
        idx.extend(rng.choice(rest, size=min(n - len(idx), len(rest)), replace=False).tolist())
    return np.array(sorted(idx))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/labeled/dataset_labeled.csv"))
    ap.add_argument("--label-col", default=LABEL)
    ap.add_argument("--out", type=Path, default=Path("output"))
    ap.add_argument("--install", action="store_true",
                    help="salin model_rf.h dan test_vectors.h ke firmware/include")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df, X, y = load_dataset(args.data, args.label_col)
    print(f"Dataset: {len(y)} sampel, siram={int(y.sum())}, tidak={int((y == 0).sum())}")

    # 1) Split 80/20 terstratifikasi
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # 2) Grid search kecil (dibatasi agar muat di ESP32) dengan 5-fold CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        param_grid={
            "n_estimators": N_ESTIMATORS_GRID,
            "max_depth": MAX_DEPTH_GRID,
            "min_samples_leaf": MIN_SAMPLES_LEAF_GRID,
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    model: RandomForestClassifier = grid.best_estimator_
    pd.DataFrame(grid.cv_results_).sort_values("rank_test_score").to_csv(args.out / "cv_results.csv", index=False)

    cv_scores = cross_validate(
        RandomForestClassifier(random_state=RANDOM_STATE, **grid.best_params_),
        X_train, y_train, cv=cv, scoring=["accuracy", "precision", "recall", "f1"])
    cv_summary = {m: {"mean": round(float(cv_scores[f"test_{m}"].mean()), 4),
                      "std": round(float(cv_scores[f"test_{m}"].std()), 4)}
                  for m in ["accuracy", "precision", "recall", "f1"]}

    # 3) Evaluasi pada test set
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
    }
    plot_confusion(cm, args.out / "confusion_matrix.png")
    importance = plot_importance(model, args.out / "feature_importance.png")

    # 4) Ekspor ke C untuk ESP32
    header = port(model, classname="RandomForest")
    header_path = args.out / "model_rf.h"
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    header_path.write_text(
        f"// Dibuat otomatis oleh ml/train_rf.py ({stamp}). Fitur: {', '.join(FEATURES)}\n"
        f"// Params: {grid.best_params_}\n" + header,
        encoding="utf-8")
    header_kb = header_path.stat().st_size / 1024
    n_nodes = int(sum(est.tree_.node_count for est in model.estimators_))

    tv_idx = pick_test_vectors(X_test, y_test)
    tv_X = X_test[tv_idx]
    tv_py = model.predict(tv_X)
    write_test_vectors(tv_X, tv_py, y_test[tv_idx], args.out / "test_vectors.h")
    joblib.dump(model, args.out / "model.joblib")

    metrics = {
        "dataset": str(args.data),
        "n_samples": int(len(y)),
        "class_counts": {"no_water_0": int((y == 0).sum()), "water_1": int(y.sum())},
        "features": FEATURES,
        "best_params": grid.best_params_,
        "cv5_train": cv_summary,
        "test": test_metrics,
        "confusion_matrix": {"labels": [0, 1], "matrix": cm.tolist()},
        "feature_importance": importance,
        "model_size": {"header_kb": round(header_kb, 1), "total_nodes": n_nodes},
        "random_state": RANDOM_STATE,
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    md = [
        "# Hasil training Random Forest", "",
        f"- Dataset: `{args.data}` ({len(y)} sampel; siram {int(y.sum())}, tidak {int((y == 0).sum())})",
        f"- Parameter terbaik: `{grid.best_params_}`",
        f"- Ukuran model: {header_kb:.1f} KB kode C, {n_nodes} node", "",
        "| Metrik | CV 5-fold (train, mean ± std) | Test set (20%) |", "| --- | --- | --- |",
    ]
    for m in ["accuracy", "precision", "recall", "f1"]:
        md.append(f"| {m} | {cv_summary[m]['mean']:.3f} ± {cv_summary[m]['std']:.3f} | {test_metrics[m]:.3f} |")
    md += ["", "Confusion matrix (baris = aktual, kolom = prediksi; 0 = tidak siram, 1 = siram):", "",
           f"| | pred 0 | pred 1 |", "| --- | --- | --- |",
           f"| aktual 0 | {cm[0, 0]} | {cm[0, 1]} |", f"| aktual 1 | {cm[1, 0]} | {cm[1, 1]} |", "",
           "Feature importance: " + ", ".join(f"{d['feature']} {d['importance']:.3f}" for d in importance)]
    (args.out / "metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(md))
    if header_kb > MAX_HEADER_KB:
        print(f"\nPERINGATAN: model_rf.h {header_kb:.0f} KB > {MAX_HEADER_KB} KB, kecilkan max_depth/n_estimators.")

    if args.install:
        FIRMWARE_INCLUDE.mkdir(parents=True, exist_ok=True)
        shutil.copy(header_path, FIRMWARE_INCLUDE / "model_rf.h")
        shutil.copy(args.out / "test_vectors.h", FIRMWARE_INCLUDE / "test_vectors.h")
        print(f"\nDisalin ke {FIRMWARE_INCLUDE} (build: pio run -e esp32dev_rf / esp32dev_rftest)")


if __name__ == "__main__":
    main()
