"""
Skenario 1 (Baseline): Cek Missing Value -> MinMaxScaler -> CNN (Conv1D) -> Evaluasi
UAS Praktikum Machine Learning 2026/2027 — Bagian II

Menjalankan pipeline pra-pemrosesan bersama, hyperparameter tuning pada subset
validasi data latih, pelatihan model CNN 1D final, pencatatan waktu komputasi
dengan time.perf_counter(), serta menyimpan seluruh metrik, tabel, dan grafik
yang dibutuhkan untuk Laporan Akhir Bab 3 & Bab 4.4–4.5.
"""

from __future__ import annotations

import io
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, Input, MaxPooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

SCENARIO_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCENARIO_DIR.parent
OUTPUT_DIR = SCENARIO_DIR / "output"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared_pipeline import RANDOM_STATE, prepare_dataset_b, print_and_save_env_info, write_text_file


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Tetapkan random seed deterministik untuk Python, NumPy, dan TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_cnn_model(
    input_shape: tuple[int, int],
    filters: int = 64,
    kernel_size: int = 3,
    dense_units: int = 64,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
) -> Sequential:
    """Bangun arsitektur CNN 1D untuk klasifikasi data tabular."""
    seq_len = input_shape[0]
    model = Sequential(name="CNN_1D_Traffic_Classifier")
    model.add(Input(shape=input_shape))
    model.add(Conv1D(filters=filters, kernel_size=kernel_size, activation="relu", padding="same"))
    if seq_len >= 2:
        model.add(MaxPooling1D(pool_size=2))
        seq_after_pool1 = seq_len // 2
    else:
        seq_after_pool1 = seq_len

    model.add(Conv1D(filters=filters * 2, kernel_size=kernel_size, activation="relu", padding="same"))
    if seq_after_pool1 >= 2:
        model.add(MaxPooling1D(pool_size=2))

    model.add(Flatten())
    model.add(Dense(dense_units, activation="relu"))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def save_model_summary(model: Sequential, output_dir: Path, filename: str) -> str:
    """Tangkap dan simpan model.summary() ke file teks serta tampilkan ke stdout."""
    stream = io.StringIO()
    model.summary(print_fn=lambda line: stream.write(line + "\n"))
    summary_str = stream.getvalue()
    print("\n=== ARSITEKTUR MODEL CNN (TABEL 3.3 / GAMBAR 3.2) ===")
    print(summary_str)
    write_text_file(output_dir, filename, summary_str)
    return summary_str


def run_hyperparameter_tuning(
    X_train_cnn: np.ndarray,
    y_train: np.ndarray,
    output_dir: Path,
    n_trials: int = 8,
    max_epochs: int = 25,
) -> tuple[dict, pd.DataFrame]:
    """
    Lakukan Random Search terkontrol pada subset validasi 20% dari X_train.
    X_test tidak pernah disentuh selama proses tuning.
    """
    print("\n" + "=" * 72)
    print("TAHAP 2: HYPERPARAMETER TUNING CNN (BAB 3.8 & 4.4)")
    print("=" * 72)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_cnn,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    search_space = {
        "filters": [32, 64, 128],
        "kernel_size": [3, 5],
        "dense_units": [32, 64, 128],
        "dropout_rate": [0.2, 0.3, 0.5],
        "learning_rate": [1e-2, 1e-3, 1e-4],
        "batch_size": [32, 64, 128],
    }

    rng = random.Random(RANDOM_STATE)
    seen_configs: set[tuple] = set()
    # Pastikan konfigurasi referensi template selalu ikut diuji di Trial 1
    candidates: list[dict] = [
        {
            "filters": 64,
            "kernel_size": 3,
            "dense_units": 64,
            "dropout_rate": 0.3,
            "learning_rate": 1e-3,
            "batch_size": 64,
        }
    ]
    seen_configs.add(tuple(candidates[0].values()))

    while len(candidates) < n_trials:
        cfg = {k: rng.choice(v) for k, v in search_space.items()}
        key = tuple(cfg.values())
        if key not in seen_configs:
            seen_configs.add(key)
            candidates.append(cfg)

    tuning_rows = []
    for idx, cfg in enumerate(candidates, start=1):
        set_global_seed(RANDOM_STATE)
        tf.keras.backend.clear_session()

        model = build_cnn_model(
            input_shape=(X_train_cnn.shape[1], X_train_cnn.shape[2]),
            filters=cfg["filters"],
            kernel_size=cfg["kernel_size"],
            dense_units=cfg["dense_units"],
            dropout_rate=cfg["dropout_rate"],
            learning_rate=cfg["learning_rate"],
        )
        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        )
        history = model.fit(
            X_tr,
            y_tr,
            validation_data=(X_val, y_val),
            epochs=max_epochs,
            batch_size=cfg["batch_size"],
            callbacks=[early_stop],
            verbose=0,
        )

        best_epoch_idx = int(np.argmin(history.history["val_loss"]))
        val_loss = float(history.history["val_loss"][best_epoch_idx])
        val_acc = float(history.history["val_accuracy"][best_epoch_idx])
        val_auc = float(history.history["val_auc"][best_epoch_idx])

        row = {
            "Trial": idx,
            "filters": cfg["filters"],
            "kernel_size": cfg["kernel_size"],
            "dense_units": cfg["dense_units"],
            "dropout_rate": cfg["dropout_rate"],
            "learning_rate": cfg["learning_rate"],
            "batch_size": cfg["batch_size"],
            "epochs_ran": len(history.history["val_loss"]),
            "val_accuracy": round(val_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_auc": round(val_auc, 4),
        }
        tuning_rows.append(row)
        print(
            f"  Trial {idx:>2}/{n_trials} | filters={cfg['filters']:>3}, k={cfg['kernel_size']}, "
            f"dense={cfg['dense_units']:>3}, drop={cfg['dropout_rate']}, lr={cfg['learning_rate']}, "
            f"bs={cfg['batch_size']:>3} -> val_acc={val_acc:.4f}, val_loss={val_loss:.4f}, val_auc={val_auc:.4f}"
        )

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.to_csv(output_dir / "hyperparameter_tuning_results.csv", index=False)

    # Pilih trial terbaik berdasarkan val_accuracy tertinggi (tie-breaker: val_loss terendah)
    best_row = tuning_df.sort_values(by=["val_accuracy", "val_loss"], ascending=[False, True]).iloc[0]
    best_params = {
        "filters": int(best_row["filters"]),
        "kernel_size": int(best_row["kernel_size"]),
        "dense_units": int(best_row["dense_units"]),
        "dropout_rate": float(best_row["dropout_rate"]),
        "learning_rate": float(best_row["learning_rate"]),
        "batch_size": int(best_row["batch_size"]),
        "best_trial": int(best_row["Trial"]),
        "tuning_val_accuracy": float(best_row["val_accuracy"]),
        "tuning_val_loss": float(best_row["val_loss"]),
    }
    write_text_file(output_dir, "best_hyperparams.json", json.dumps(best_params, indent=2))

    print("\n--- Konfigurasi Hyperparameter Terbaik (Tabel 4.4) ---")
    print(json.dumps(best_params, indent=2))
    return best_params, tuning_df


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Hitung Akurasi, Presisi, Recall, F1-Score, dan ROC-AUC."""
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "Akurasi": float(accuracy_score(y_true, y_pred)),
        "Presisi": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "AUC": float(roc_auc_score(y_true, y_prob)),
    }


def save_scenario_plots(
    y_test: np.ndarray,
    y_test_prob: np.ndarray,
    history_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Simpan Gambar 4.5 (Confusion Matrix), 4.6 (Kurva ROC), dan 4.7 (Learning Curve)."""
    sns.set_theme(style="whitegrid")
    y_test_pred = (y_test_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_test_pred)

    # 1. Gambar 4.5: Confusion Matrix
    plt.figure(figsize=(6.2, 5.2))
    ax = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["0: Normal", "1: Padat"],
        yticklabels=["0: Normal", "1: Padat"],
        annot_kws={"size": 12, "weight": "bold"},
    )
    ax.set_xlabel("Prediksi Model", fontsize=11)
    ax.set_ylabel("Aktual", fontsize=11)
    ax.set_title("Confusion Matrix — Skenario 1 (Baseline CNN)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "4.5_confusion_matrix_s1.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Gambar 4.6: Kurva ROC & Nilai AUC
    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    auc_val = roc_auc_score(y_test, y_test_prob)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(output_dir / "s1_roc_points.csv", index=False)

    plt.figure(figsize=(6.5, 5.2))
    plt.plot(fpr, tpr, color="#2563eb", linewidth=2.2, label=f"S1 Baseline CNN (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.4, label="Random Classifier (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    plt.title("Kurva ROC — Skenario 1 (Baseline CNN)", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "4.6_roc_curve_s1.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Gambar 4.7: Learning Curve (Accuracy & Loss)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(history_df["accuracy"], label="Training Accuracy", linewidth=2, color="#2563eb")
    axes[0].plot(history_df["val_accuracy"], label="Validation Accuracy", linewidth=2, color="#f97316")
    axes[0].set_title("Accuracy Curve — Skenario 1 (Baseline)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(history_df["loss"], label="Training Loss", linewidth=2, color="#2563eb")
    axes[1].plot(history_df["val_loss"], label="Validation Loss", linewidth=2, color="#f97316")
    axes[1].set_title("Loss Curve — Skenario 1 (Baseline)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_dir / "4.7_learning_curve_s1.png", dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print_and_save_env_info(OUTPUT_DIR)

    # 1. Pra-pemrosesan & split 80:20 identik
    data = prepare_dataset_b(output_dir=OUTPUT_DIR, save_artifacts=True)
    X_train_scaled = data["X_train_scaled"]
    X_test_scaled = data["X_test_scaled"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    n_features = data["n_features_after_encoding"]

    # Reshape ke (n_samples, n_features, 1) untuk Conv1D
    X_train_cnn = X_train_scaled.reshape((X_train_scaled.shape[0], n_features, 1))
    X_test_cnn = X_test_scaled.reshape((X_test_scaled.shape[0], n_features, 1))
    print(f"\nDimensi Masukan CNN Skenario 1: X_train={X_train_cnn.shape}, X_test={X_test_cnn.shape}")

    # 2. Hyperparameter Tuning (pada subset validasi X_train)
    best_params, _ = run_hyperparameter_tuning(X_train_cnn, y_train, OUTPUT_DIR)

    # 3. Pelatihan Model Final Skenario 1
    print("\n" + "=" * 72)
    print("TAHAP 3: PELATIHAN MODEL FINAL SKENARIO 1 (BASELINE CNN)")
    print("=" * 72)

    set_global_seed(RANDOM_STATE)
    tf.keras.backend.clear_session()

    model = build_cnn_model(
        input_shape=(n_features, 1),
        filters=best_params["filters"],
        kernel_size=best_params["kernel_size"],
        dense_units=best_params["dense_units"],
        dropout_rate=best_params["dropout_rate"],
        learning_rate=best_params["learning_rate"],
    )
    save_model_summary(model, OUTPUT_DIR, "model_summary_s1.txt")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    t_train_start = time.perf_counter()
    history = model.fit(
        X_train_cnn,
        y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=best_params["batch_size"],
        callbacks=[early_stop],
        verbose=2,
    )
    train_time = time.perf_counter() - t_train_start

    history_df = pd.DataFrame(history.history)
    history_df.index = range(1, len(history_df) + 1)
    history_df.index.name = "epoch"
    history_df.to_csv(OUTPUT_DIR / "s1_training_history.csv")

    model_path = OUTPUT_DIR / "cnn_s1_baseline.keras"
    model.save(model_path)
    print(f"\nModel Skenario 1 disimpan ke : {model_path}")
    print(f"Epoch berjalan               : {len(history_df)} (early stopping patience=10)")
    print(f"Waktu Training               : {train_time:.4f} detik")

    # 4. Evaluasi pada Data Latih & Data Uji
    print("\n" + "=" * 72)
    print("TAHAP 4: EVALUASI SKENARIO 1 (DATA LATIH & DATA UJI)")
    print("=" * 72)

    y_train_prob = model.predict(X_train_cnn, batch_size=256, verbose=0).ravel()

    t_test_start = time.perf_counter()
    y_test_prob = model.predict(X_test_cnn, batch_size=256, verbose=0).ravel()
    test_time = time.perf_counter() - t_test_start

    train_metrics = compute_classification_metrics(y_train, y_train_prob)
    test_metrics = compute_classification_metrics(y_test, y_test_prob)

    eval_table = pd.DataFrame(
        [
            {"Metrik": "Akurasi", "Data Latih": round(train_metrics["Akurasi"], 4), "Data Uji": round(test_metrics["Akurasi"], 4)},
            {"Metrik": "Presisi", "Data Latih": round(train_metrics["Presisi"], 4), "Data Uji": round(test_metrics["Presisi"], 4)},
            {"Metrik": "Recall", "Data Latih": round(train_metrics["Recall"], 4), "Data Uji": round(test_metrics["Recall"], 4)},
            {"Metrik": "F1-Score", "Data Latih": round(train_metrics["F1-Score"], 4), "Data Uji": round(test_metrics["F1-Score"], 4)},
            {"Metrik": "AUC", "Data Latih": round(train_metrics["AUC"], 4), "Data Uji": round(test_metrics["AUC"], 4)},
            {"Metrik": "Waktu Training (detik)", "Data Latih": round(train_time, 4), "Data Uji": np.nan},
            {"Metrik": "Waktu Testing (detik)", "Data Latih": np.nan, "Data Uji": round(test_time, 4)},
        ]
    )
    eval_table.to_csv(OUTPUT_DIR / "s1_evaluasi_metrics.csv", index=False)

    print("\n--- TABEL 4.5 HASIL EVALUASI SKENARIO 1 (BASELINE) ---")
    print(eval_table.to_string(index=False))

    y_test_pred = (y_test_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_test_pred)
    tn, fp, fn, tp = cm.ravel()
    cls_report = classification_report(y_test, y_test_pred, target_names=["Normal (0)", "Padat (1)"], digits=4)

    target_status = "TERCAPAI" if test_metrics["Akurasi"] > 0.85 else "BELUM TERCAPAI"
    overfit_gap = (train_metrics["Akurasi"] - test_metrics["Akurasi"]) * 100

    report_lines = [
        "=== LAPORAN EVALUASI SKENARIO 1 (BASELINE CNN) ===",
        f"Jumlah Fitur Masukan       : {n_features} -> reshape ({n_features}, 1)",
        f"Epoch Terakhir / Terbaik   : {len(history_df)} / {int(np.argmin(history_df['val_loss'])) + 1}",
        f"Waktu Training             : {train_time:.4f} detik",
        f"Waktu Testing              : {test_time:.4f} detik",
        f"Akurasi Uji                : {test_metrics['Akurasi'] * 100:.2f}% -> Target > 85%: {target_status}",
        f"Selisih Akurasi Train-Test : {overfit_gap:.2f}%",
        "",
        "--- Confusion Matrix Data Uji ---",
        f"TN (Normal tepat)          : {tn:,}",
        f"FP (Normal salah Padat)    : {fp:,}",
        f"FN (Padat luput/salah)     : {fn:,}",
        f"TP (Padat tepat)           : {tp:,}",
        "",
        "--- Classification Report (Data Uji) ---",
        cls_report,
    ]
    report_text = "\n".join(report_lines)
    print("\n" + report_text)
    write_text_file(OUTPUT_DIR, "s1_classification_report.txt", report_text)

    # 5. Simpan Visualisasi
    save_scenario_plots(y_test, y_test_prob, history_df, OUTPUT_DIR)
    print(f"\nSeluruh artefak & grafik Skenario 1 tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
