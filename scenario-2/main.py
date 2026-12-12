"""
Skenario 2 (Ekstraksi Fitur): Cek Missing Value -> MinMaxScaler -> PCA -> CNN -> Evaluasi
UAS Praktikum Machine Learning 2026/2027 — Bagian II

Menjalankan pipeline pra-pemrosesan bersama (identik Skenario 1), ekstraksi fitur
PCA (fit HANYA pada X_train_scaled), pelatihan CNN 1D dengan hyperparameter
terbaik dari Skenario 1, pencatatan waktu komputasi, penyimpanan artefak Bab 4.2 & 4.6,
serta komparasi otomatis S2 vs S1 (Bab 4.11, 4.12, dan 4.14).
"""

from __future__ import annotations

import io
import json
import os
import random
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.decomposition import PCA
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
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, Input, MaxPooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

SCENARIO_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCENARIO_DIR.parent
OUTPUT_DIR = SCENARIO_DIR / "output"
S1_OUTPUT_DIR = ROOT_DIR / "scenario-1" / "output"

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
    """Bangun arsitektur CNN 1D dengan guard dimensi MaxPooling1D terhadap panjang fitur k."""
    seq_len = input_shape[0]
    eff_kernel = min(kernel_size, max(1, seq_len))
    model = Sequential(name="CNN_1D_PCA_Traffic_Classifier")
    model.add(Input(shape=input_shape))
    model.add(Conv1D(filters=filters, kernel_size=eff_kernel, activation="relu", padding="same"))
    if seq_len >= 2:
        model.add(MaxPooling1D(pool_size=2))
        seq_after_pool1 = seq_len // 2
    else:
        seq_after_pool1 = seq_len

    eff_kernel_2 = min(kernel_size, max(1, seq_after_pool1))
    model.add(Conv1D(filters=filters * 2, kernel_size=eff_kernel_2, activation="relu", padding="same"))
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
    print("\n=== ARSITEKTUR MODEL CNN SKENARIO 2 (PCA) ===")
    print(summary_str)
    write_text_file(output_dir, filename, summary_str)
    return summary_str


def load_best_hyperparams(s1_output_dir: Path) -> dict:
    """Muat hyperparameter terbaik dari Skenario 1 agar perbandingan antar skenario adil."""
    hp_path = s1_output_dir / "best_hyperparams.json"
    if not hp_path.exists():
        raise FileNotFoundError(
            f"File hyperparameter Skenario 1 tidak ditemukan di {hp_path}. Jalankan scenario-1 terlebih dahulu."
        )
    with hp_path.open("r", encoding="utf-8") as f:
        params = json.load(f)
    print("\n--- Memuat Hyperparameter Terbaik dari Skenario 1 ---")
    print(json.dumps(params, indent=2))
    return params


def run_pca_extraction(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    data_meta: dict,
    output_dir: Path,
    variance_threshold: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, PCA, int]:
    """
    Lakukan PCA (fit HANYA pada X_train_scaled) dengan target varians kumulatif 95%.
    Menyimpan Tabel 4.1, Tabel 4.2, Gambar 4.3, dan objek pca.pkl.
    """
    print("\n" + "=" * 72)
    print("TAHAP 2: EKSTRAKSI FITUR PCA BEBAS DATA LEAKAGE (BAB 3.5 & 4.2)")
    print("=" * 72)

    n_features = data_meta["n_features_after_encoding"]

    # PCA penuh untuk kurva cumulative explained variance (Gambar 4.3)
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_train_scaled)
    cum_var_full = np.cumsum(pca_full.explained_variance_ratio_)

    # PCA terpilih mempertahankan >= 95% varians kumulatif (fit HANYA di X_train_scaled)
    pca = PCA(n_components=variance_threshold, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    k_components = int(pca.n_components_)

    joblib.dump(pca, output_dir / "pca.pkl")

    retained_var_pct = float(np.sum(pca.explained_variance_ratio_) * 100.0)
    reduction_pct = float((n_features - k_components) / n_features * 100.0)

    print(f"Jumlah fitur sebelum PCA           : {n_features}")
    print(f"Jumlah komponen utama PCA (k)      : {k_components}")
    print(f"Total varians yang dipertahankan   : {retained_var_pct:.2f}% (ambang >= {variance_threshold * 100:.0f}%)")
    print(f"Persentase reduksi dimensi         : {reduction_pct:.2f}%")
    print(f"Shape X_train_pca                  : {X_train_pca.shape}")
    print(f"Shape X_test_pca                   : {X_test_pca.shape}")

    # Tabel 4.1: Input dan Output Fitur pada Setiap Tahap
    tabel_4_1 = pd.DataFrame(
        [
            {"No": 1, "Tahap": "Dataset mentah", "Input Fitur": data_meta["n_raw_cols"], "Output Fitur": data_meta["n_raw_cols"], "Dipakai pada": "S1-S6"},
            {"No": 2, "Tahap": "Setelah rekayasa fitur waktu & seleksi dasar", "Input Fitur": data_meta["n_raw_cols"], "Output Fitur": data_meta["n_features_before_encoding"], "Dipakai pada": "S1-S6"},
            {"No": 3, "Tahap": "Setelah encoding (One-Hot)", "Input Fitur": data_meta["n_features_before_encoding"], "Output Fitur": n_features, "Dipakai pada": "S1-S6"},
            {"No": 4, "Tahap": "Setelah MinMaxScaler", "Input Fitur": n_features, "Output Fitur": n_features, "Dipakai pada": "S1-S6"},
            {"No": 5, "Tahap": f"Setelah PCA (varians >= {variance_threshold * 100:.0f}%)", "Input Fitur": n_features, "Output Fitur": k_components, "Dipakai pada": "S2, S5, S6"},
            {"No": 6, "Tahap": "Masukan CNN (tanpa PCA)", "Input Fitur": n_features, "Output Fitur": f"({n_features}, 1)", "Dipakai pada": "S1, S3, S4"},
            {"No": 7, "Tahap": "Masukan CNN (dengan PCA)", "Input Fitur": k_components, "Output Fitur": f"({k_components}, 1)", "Dipakai pada": "S2, S5, S6"},
        ]
    )
    tabel_4_1.to_csv(output_dir / "s2_input_output_fitur.csv", index=False)

    # Tabel 4.2: Explained Variance Ratio Komponen Utama PCA
    cum_ratios = np.cumsum(pca.explained_variance_ratio_)
    tabel_4_2 = pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, k_components + 1)],
            "explained_variance": np.round(pca.explained_variance_, 6),
            "explained_variance_ratio": np.round(pca.explained_variance_ratio_, 6),
            "cumulative_explained_variance_ratio": np.round(cum_ratios, 6),
        }
    )
    tabel_4_2.to_csv(output_dir / "s2_pca_explained_variance.csv", index=False)

    print("\n--- TABEL 4.1 INPUT DAN OUTPUT FITUR ---")
    print(tabel_4_1.to_string(index=False))
    print("\n--- TABEL 4.2 EXPLAINED VARIANCE RATIO PCA ---")
    print(tabel_4_2.to_string(index=False))

    # Gambar 4.3: Grafik Cumulative Explained Variance PCA
    sns.set_theme(style="whitegrid")
    comp_idx = np.arange(1, len(cum_var_full) + 1)
    plt.figure(figsize=(8.5, 5.0))
    plt.plot(comp_idx, cum_var_full * 100, marker="o", linewidth=2.2, color="#2563eb", label="Cumulative Explained Variance (%)")
    plt.axhline(variance_threshold * 100, color="#dc2626", linestyle="--", linewidth=1.8, label=f"Ambang Batas {variance_threshold * 100:.0f}%")
    plt.axvline(k_components, color="#16a34a", linestyle=":", linewidth=2.0, label=f"Terpilih k = {k_components} komponen ({retained_var_pct:.2f}%)")
    plt.scatter([k_components], [retained_var_pct], color="#16a34a", s=85, zorder=5)
    plt.xticks(comp_idx)
    plt.xlabel("Jumlah Komponen Utama (PC)", fontsize=11)
    plt.ylabel("Cumulative Explained Variance (%)", fontsize=11)
    plt.title("Kurva Cumulative Explained Variance PCA (Data Latih)", fontsize=12, fontweight="bold")
    plt.ylim(0, 105)
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "4.3_pca_cumulative_variance.png", dpi=150, bbox_inches="tight")
    plt.close()

    return X_train_pca, X_test_pca, pca, k_components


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


def save_s2_plots(
    y_test: np.ndarray,
    y_test_prob: np.ndarray,
    history_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Simpan Gambar 4.8 (Confusion Matrix), 4.9 (Kurva ROC), dan 4.10 (Learning Curve)."""
    sns.set_theme(style="whitegrid")
    y_test_pred = (y_test_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_test_pred)

    # 1. Gambar 4.8: Confusion Matrix S2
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
    ax.set_title("Confusion Matrix — Skenario 2 (PCA + CNN)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "4.8_confusion_matrix_s2.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Gambar 4.9: Kurva ROC S2
    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    auc_val = roc_auc_score(y_test, y_test_prob)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(output_dir / "s2_roc_points.csv", index=False)

    plt.figure(figsize=(6.5, 5.2))
    plt.plot(fpr, tpr, color="#0d9488", linewidth=2.2, label=f"S2 PCA + CNN (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.4, label="Random Classifier (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    plt.title("Kurva ROC — Skenario 2 (PCA + CNN)", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "4.9_roc_curve_s2.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Gambar 4.10: Learning Curve S2
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(history_df["accuracy"], label="Training Accuracy", linewidth=2, color="#0d9488")
    axes[0].plot(history_df["val_accuracy"], label="Validation Accuracy", linewidth=2, color="#f97316")
    axes[0].set_title("Accuracy Curve — Skenario 2 (PCA + CNN)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(history_df["loss"], label="Training Loss", linewidth=2, color="#0d9488")
    axes[1].plot(history_df["val_loss"], label="Validation Loss", linewidth=2, color="#f97316")
    axes[1].set_title("Loss Curve — Skenario 2 (PCA + CNN)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_dir / "4.10_learning_curve_s2.png", dpi=150, bbox_inches="tight")
    plt.close()


def compare_s1_and_s2(
    s2_test_metrics: dict[str, float],
    s2_train_time: float,
    s2_test_time: float,
    n_features_s1: int,
    k_components_s2: int,
    s1_output_dir: Path,
    s2_output_dir: Path,
) -> None:
    """Bandingkan hasil Skenario 1 dan Skenario 2 untuk Bab 4.11, 4.12, dan 4.14."""
    s1_metrics_path = s1_output_dir / "s1_evaluasi_metrics.csv"
    if not s1_metrics_path.exists():
        print("\n[INFO] File s1_evaluasi_metrics.csv belum ditemukan; komparasi S1 vs S2 dilewati.")
        return

    s1_df = pd.read_csv(s1_metrics_path).set_index("Metrik")
    s1_test = {
        "Akurasi": float(s1_df.loc["Akurasi", "Data Uji"]),
        "Presisi": float(s1_df.loc["Presisi", "Data Uji"]),
        "Recall": float(s1_df.loc["Recall", "Data Uji"]),
        "F1-Score": float(s1_df.loc["F1-Score", "Data Uji"]),
        "AUC": float(s1_df.loc["AUC", "Data Uji"]),
        "Waktu Train (s)": float(s1_df.loc["Waktu Training (detik)", "Data Latih"]),
        "Waktu Test (s)": float(s1_df.loc["Waktu Testing (detik)", "Data Uji"]),
    }

    comp_df = pd.DataFrame(
        [
            {
                "Skenario": "S1 Baseline (MinMaxScaler + CNN)",
                "Jumlah Fitur": n_features_s1,
                "Akurasi": round(s1_test["Akurasi"], 4),
                "Presisi": round(s1_test["Presisi"], 4),
                "Recall": round(s1_test["Recall"], 4),
                "F1-Score": round(s1_test["F1-Score"], 4),
                "AUC": round(s1_test["AUC"], 4),
                "Waktu Train (s)": round(s1_test["Waktu Train (s)"], 4),
                "Waktu Test (s)": round(s1_test["Waktu Test (s)"], 4),
            },
            {
                "Skenario": "S2 PCA (MinMaxScaler + PCA + CNN)",
                "Jumlah Fitur": k_components_s2,
                "Akurasi": round(s2_test_metrics["Akurasi"], 4),
                "Presisi": round(s2_test_metrics["Presisi"], 4),
                "Recall": round(s2_test_metrics["Recall"], 4),
                "F1-Score": round(s2_test_metrics["F1-Score"], 4),
                "AUC": round(s2_test_metrics["AUC"], 4),
                "Waktu Train (s)": round(s2_train_time, 4),
                "Waktu Test (s)": round(s2_test_time, 4),
            },
        ]
    )
    comp_df.to_csv(s2_output_dir / "s1_vs_s2_comparison.csv", index=False)

    delta_train_pct = (s2_train_time - s1_test["Waktu Train (s)"]) / s1_test["Waktu Train (s)"] * 100.0
    delta_df = pd.DataFrame(
        [
            {
                "Pasangan": "S2 - S1",
                "Delta_Fitur": k_components_s2 - n_features_s1,
                "Delta_Akurasi": round(s2_test_metrics["Akurasi"] - s1_test["Akurasi"], 4),
                "Delta_Presisi": round(s2_test_metrics["Presisi"] - s1_test["Presisi"], 4),
                "Delta_Recall": round(s2_test_metrics["Recall"] - s1_test["Recall"], 4),
                "Delta_F1_Score": round(s2_test_metrics["F1-Score"] - s1_test["F1-Score"], 4),
                "Delta_AUC": round(s2_test_metrics["AUC"] - s1_test["AUC"], 4),
                "Delta_Waktu_Train_s": round(s2_train_time - s1_test["Waktu Train (s)"], 4),
                "Delta_Waktu_Train_pct": round(delta_train_pct, 2),
                "Delta_Waktu_Test_s": round(s2_test_time - s1_test["Waktu Test (s)"], 4),
            }
        ]
    )
    delta_df.to_csv(s2_output_dir / "delta_s2_minus_s1.csv", index=False)

    print("\n" + "=" * 72)
    print("TAHAP 5: KOMPARASI SKENARIO 1 VS SKENARIO 2 (BAB 4.11, 4.12, 4.14)")
    print("=" * 72)
    print(comp_df.to_string(index=False))
    print("\n--- Selisih Kinerja Akibat PCA (S2 - S1 / Tabel 4.12 Parsial) ---")
    print(delta_df.to_string(index=False))

    # Plot 1: Grouped Bar Chart Metrik S1 vs S2
    sns.set_theme(style="whitegrid")
    metrics_names = ["Akurasi", "Presisi", "Recall", "F1-Score", "AUC"]
    s1_vals = [s1_test[m] for m in metrics_names]
    s2_vals = [s2_test_metrics[m] for m in metrics_names]

    x = np.arange(len(metrics_names))
    width = 0.35
    plt.figure(figsize=(9.5, 5.2))
    bars1 = plt.bar(x - width / 2, s1_vals, width, label="S1 Baseline", color="#2563eb")
    bars2 = plt.bar(x + width / 2, s2_vals, width, label="S2 PCA", color="#0d9488")
    for b in list(bars1) + list(bars2):
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=8.5)
    plt.xticks(x, metrics_names, fontsize=10.5)
    plt.ylim(0, 1.12)
    plt.ylabel("Skor Metrik", fontsize=11)
    plt.title("Perbandingan Metrik Data Uji: Skenario 1 (Baseline) vs Skenario 2 (PCA)", fontsize=12, fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(s2_output_dir / "perbandingan_metrik_s1_s2.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 2: Overlay Kurva ROC S1 vs S2
    s1_roc_path = s1_output_dir / "s1_roc_points.csv"
    s2_roc_path = s2_output_dir / "s2_roc_points.csv"
    if s1_roc_path.exists() and s2_roc_path.exists():
        roc1 = pd.read_csv(s1_roc_path)
        roc2 = pd.read_csv(s2_roc_path)
        plt.figure(figsize=(6.8, 5.2))
        plt.plot(roc1["fpr"], roc1["tpr"], color="#2563eb", linewidth=2.2, label=f"S1 Baseline (AUC = {s1_test['AUC']:.4f})")
        plt.plot(roc2["fpr"], roc2["tpr"], color="#0d9488", linewidth=2.2, label=f"S2 PCA (AUC = {s2_test_metrics['AUC']:.4f})")
        plt.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.3, label="Random (AUC = 0.5000)")
        plt.xlabel("False Positive Rate", fontsize=11)
        plt.ylabel("True Positive Rate", fontsize=11)
        plt.title("Perbandingan Kurva ROC: Skenario 1 vs Skenario 2", fontsize=12, fontweight="bold")
        plt.legend(loc="lower right")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(s2_output_dir / "perbandingan_roc_s1_s2.png", dpi=150, bbox_inches="tight")
        plt.close()

    # Plot 3: Perbandingan Waktu Training & Testing S1 vs S2
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    scenarios_short = ["S1 Baseline", "S2 PCA"]

    train_times = [s1_test["Waktu Train (s)"], s2_train_time]
    b_tr = axes[0].bar(scenarios_short, train_times, color=["#2563eb", "#0d9488"], width=0.5)
    for b in b_tr:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2f}s", ha="center", va="bottom", fontsize=10)
    axes[0].set_title("Waktu Training (detik)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Detik")
    axes[0].set_ylim(0, max(train_times) * 1.18)

    test_times = [s1_test["Waktu Test (s)"], s2_test_time]
    b_te = axes[1].bar(scenarios_short, test_times, color=["#2563eb", "#0d9488"], width=0.5)
    for b in b_te:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.4f}s", ha="center", va="bottom", fontsize=10)
    axes[1].set_title("Waktu Testing (detik)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Detik")
    axes[1].set_ylim(0, max(test_times) * 1.18)

    plt.suptitle("Perbandingan Waktu Komputasi: Skenario 1 vs Skenario 2", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(s2_output_dir / "perbandingan_waktu_s1_s2.png", dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print_and_save_env_info(OUTPUT_DIR)

    # 1. Pra-pemrosesan & split 80:20 identik dengan Skenario 1
    data = prepare_dataset_b(output_dir=OUTPUT_DIR, save_artifacts=False)
    X_train_scaled = data["X_train_scaled"]
    X_test_scaled = data["X_test_scaled"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    n_features = data["n_features_after_encoding"]

    # 2. Ekstraksi Fitur PCA (fit HANYA pada X_train_scaled)
    X_train_pca, X_test_pca, _, k_components = run_pca_extraction(
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        data_meta=data,
        output_dir=OUTPUT_DIR,
        variance_threshold=0.95,
    )

    # Reshape ke (n_samples, k_components, 1) untuk Conv1D
    X_train_cnn = X_train_pca.reshape((X_train_pca.shape[0], k_components, 1))
    X_test_cnn = X_test_pca.reshape((X_test_pca.shape[0], k_components, 1))
    print(f"\nDimensi Masukan CNN Skenario 2 (PCA): X_train={X_train_cnn.shape}, X_test={X_test_cnn.shape}")

    # 3. Pelatihan Model CNN Skenario 2 dengan Hyperparameter Terbaik Skenario 1
    best_params = load_best_hyperparams(S1_OUTPUT_DIR)

    print("\n" + "=" * 72)
    print("TAHAP 3: PELATIHAN MODEL SKENARIO 2 (PCA + CNN)")
    print("=" * 72)

    set_global_seed(RANDOM_STATE)
    tf.keras.backend.clear_session()

    model = build_cnn_model(
        input_shape=(k_components, 1),
        filters=best_params["filters"],
        kernel_size=best_params["kernel_size"],
        dense_units=best_params["dense_units"],
        dropout_rate=best_params["dropout_rate"],
        learning_rate=best_params["learning_rate"],
    )
    save_model_summary(model, OUTPUT_DIR, "model_summary_s2.txt")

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
    history_df.to_csv(OUTPUT_DIR / "s2_training_history.csv")

    model_path = OUTPUT_DIR / "cnn_s2_pca.keras"
    model.save(model_path)
    print(f"\nModel Skenario 2 disimpan ke : {model_path}")
    print(f"Epoch berjalan               : {len(history_df)} (early stopping patience=10)")
    print(f"Waktu Training               : {train_time:.4f} detik")

    # 4. Evaluasi pada Data Latih & Data Uji
    print("\n" + "=" * 72)
    print("TAHAP 4: EVALUASI SKENARIO 2 (DATA LATIH & DATA UJI)")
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
    eval_table.to_csv(OUTPUT_DIR / "s2_evaluasi_metrics.csv", index=False)

    print("\n--- TABEL 4.6 HASIL EVALUASI SKENARIO 2 (PCA + CNN) ---")
    print(eval_table.to_string(index=False))

    y_test_pred = (y_test_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_test_pred)
    tn, fp, fn, tp = cm.ravel()
    cls_report = classification_report(y_test, y_test_pred, target_names=["Normal (0)", "Padat (1)"], digits=4)

    target_status = "TERCAPAI" if test_metrics["Akurasi"] > 0.85 else "BELUM TERCAPAI"
    overfit_gap = (train_metrics["Akurasi"] - test_metrics["Akurasi"]) * 100

    report_lines = [
        "=== LAPORAN EVALUASI SKENARIO 2 (PCA + CNN) ===",
        f"Fitur Awal -> Komponen PCA : {n_features} -> {k_components} komponen (reduksi {(n_features - k_components)/n_features*100:.2f}%)",
        f"Bentuk Masukan CNN         : ({k_components}, 1)",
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
    write_text_file(OUTPUT_DIR, "s2_classification_report.txt", report_text)

    # 5. Simpan Visualisasi S2 & Komparasi S1 vs S2
    save_s2_plots(y_test, y_test_prob, history_df, OUTPUT_DIR)
    compare_s1_and_s2(
        s2_test_metrics=test_metrics,
        s2_train_time=train_time,
        s2_test_time=test_time,
        n_features_s1=n_features,
        k_components_s2=k_components,
        s1_output_dir=S1_OUTPUT_DIR,
        s2_output_dir=OUTPUT_DIR,
    )
    print(f"\nSeluruh artefak & grafik Skenario 2 tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
