"""
Skenario 6 (Seleksi/Ekstraksi Fitur + Imbalanced Data 2):
Cek Missing Value -> MinMaxScaler -> PCA -> SMOTE-ENN -> CNN -> Evaluasi
UAS Praktikum Machine Learning 2026/2027 — Bagian II

Menjalankan pipeline pra-pemrosesan bersama (identik S1, S2, S4), ekstraksi fitur
PCA (fit HANYA pada subset latih, varians kumulatif >= 95%), penanganan
ketidakseimbangan kelas menggunakan SMOTE-ENN pada ruang fitur PCA (HANYA subset
latih), pelatihan CNN 1D dengan hyperparameter terbaik Skenario 1, pencatatan
waktu komputasi, penyimpanan artefak laporan, serta komparasi S6 vs S1, S2, S4.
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
from imblearn.combine import SMOTEENN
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
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, Input, MaxPooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

SCENARIO_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCENARIO_DIR.parent
OUTPUT_DIR = SCENARIO_DIR / "output"
S1_OUTPUT_DIR = ROOT_DIR / "scenario-1" / "output"
S2_OUTPUT_DIR = ROOT_DIR / "scenario-2" / "output"
S4_OUTPUT_DIR = ROOT_DIR / "scenario-4" / "output"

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
    """Bangun arsitektur CNN 1D dengan guard dimensi MaxPooling1D terhadap panjang komponen PCA k."""
    seq_len = input_shape[0]
    eff_kernel = min(kernel_size, max(1, seq_len))
    model = Sequential(name="CNN_1D_PCA_SMOTEENN_Traffic_Classifier")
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
    print("\n=== ARSITEKTUR MODEL CNN SKENARIO 6 (PCA + SMOTE-ENN) ===")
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
    X_tr_sub: np.ndarray,
    X_val_real: np.ndarray,
    X_train_full: np.ndarray,
    X_test_scaled: np.ndarray,
    n_features: int,
    output_dir: Path,
    variance_threshold: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]:
    """
    Lakukan ekstraksi fitur PCA (fit HANYA pada subset training X_tr_sub)
    dengan target varians kumulatif >= 95% untuk mencegah data leakage.
    """
    print("\n" + "=" * 72)
    print("TAHAP 2: EKSTRAKSI FITUR PCA BEBAS DATA LEAKAGE (HANYA SUBSET LATIH)")
    print("=" * 72)

    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_tr_sub)
    cum_var_full = np.cumsum(pca_full.explained_variance_ratio_)

    t_pca_start = time.perf_counter()
    pca = PCA(n_components=variance_threshold, random_state=RANDOM_STATE)
    X_tr_pca = pca.fit_transform(X_tr_sub)
    X_val_pca = pca.transform(X_val_real)
    X_train_full_pca = pca.transform(X_train_full)
    X_test_pca = pca.transform(X_test_scaled)
    pca_time = time.perf_counter() - t_pca_start

    k_components = int(pca.n_components_)
    joblib.dump(pca, output_dir / "pca.pkl")

    retained_var_pct = float(np.sum(pca.explained_variance_ratio_) * 100.0)
    reduction_pct = float((n_features - k_components) / n_features * 100.0)

    print(f"Jumlah fitur sebelum PCA           : {n_features}")
    print(f"Jumlah komponen utama PCA (k)      : {k_components}")
    print(f"Total varians yang dipertahankan   : {retained_var_pct:.2f}% (ambang >= {variance_threshold * 100:.0f}%)")
    print(f"Persentase reduksi dimensi         : {reduction_pct:.2f}%")
    print(f"Waktu ekstraksi PCA                : {pca_time:.4f} detik")

    cum_ratios = np.cumsum(pca.explained_variance_ratio_)
    pca_table = pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, k_components + 1)],
            "explained_variance": np.round(pca.explained_variance_, 6),
            "explained_variance_ratio": np.round(pca.explained_variance_ratio_, 6),
            "cumulative_explained_variance_ratio": np.round(cum_ratios, 6),
        }
    )
    pca_table.to_csv(output_dir / "s6_pca_explained_variance.csv", index=False)

    sns.set_theme(style="whitegrid")
    comp_idx = np.arange(1, len(cum_var_full) + 1)
    plt.figure(figsize=(8.5, 5.0))
    plt.plot(comp_idx, cum_var_full * 100, marker="o", linewidth=2.2, color="#0d9488", label="Cumulative Explained Variance (%)")
    plt.axhline(variance_threshold * 100, color="#dc2626", linestyle="--", linewidth=1.8, label=f"Ambang Batas {variance_threshold * 100:.0f}%")
    plt.axvline(k_components, color="#16a34a", linestyle=":", linewidth=2.0, label=f"Terpilih k = {k_components} komponen ({retained_var_pct:.2f}%)")
    plt.scatter([k_components], [retained_var_pct], color="#16a34a", s=85, zorder=5)
    plt.xticks(comp_idx)
    plt.xlabel("Jumlah Komponen Utama (PC)", fontsize=11)
    plt.ylabel("Cumulative Explained Variance (%)", fontsize=11)
    plt.title("Kurva Cumulative Explained Variance PCA — Skenario 6", fontsize=12, fontweight="bold")
    plt.ylim(0, 105)
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "4.3_pca_cumulative_variance_s6.png", dpi=150, bbox_inches="tight")
    plt.close()

    return X_tr_pca, X_val_pca, X_train_full_pca, X_test_pca, k_components, pca_time


def run_smote_enn(
    X_tr_pca: np.ndarray,
    y_tr_sub: np.ndarray,
    output_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """
    Terapkan SMOTE-ENN pada data latih hasil PCA (bukan validation/test)
    untuk mencegah data leakage dan menjaga validasi EarlyStopping tetap objektif.
    """
    print("\n" + "=" * 72)
    print("TAHAP 3: PENANGANAN IMBALANCED DATA DENGAN SMOTE-ENN (SETELAH PCA)")
    print("=" * 72)

    before_0 = int((y_tr_sub == 0).sum())
    before_1 = int((y_tr_sub == 1).sum())
    before_total = len(y_tr_sub)
    ir_before = before_0 / max(1, before_1)

    t_res_start = time.perf_counter()
    smote_enn = SMOTEENN(random_state=RANDOM_STATE)
    X_res, y_res = smote_enn.fit_resample(X_tr_pca, y_tr_sub)
    resample_time = time.perf_counter() - t_res_start

    # Acak urutan hasil resampling agar batch pelatihan tidak bias kelas
    rng = np.random.default_rng(RANDOM_STATE)
    perm = rng.permutation(len(y_res))
    X_res = X_res[perm]
    y_res = y_res[perm]

    after_0 = int((y_res == 0).sum())
    after_1 = int((y_res == 1).sum())
    after_total = len(y_res)
    ir_after = max(after_0, after_1) / max(1, min(after_0, after_1))

    res_stats = {
        "before_total": before_total,
        "before_0": before_0,
        "before_1": before_1,
        "ir_before": round(ir_before, 4),
        "after_total": after_total,
        "after_0": after_0,
        "after_1": after_1,
        "ir_after": round(ir_after, 4),
        "resample_time_s": round(resample_time, 4),
    }

    summary_df = pd.DataFrame(
        [
            {
                "Tahap": "Sebelum SMOTE-ENN (PCA Train Subset)",
                "Kelas 0 (Normal)": before_0,
                "Kelas 1 (Padat)": before_1,
                "Total": before_total,
                "Imbalance Ratio": round(ir_before, 2),
            },
            {
                "Tahap": "Sesudah SMOTE-ENN (PCA Resampled)",
                "Kelas 0 (Normal)": after_0,
                "Kelas 1 (Padat)": after_1,
                "Total": after_total,
                "Imbalance Ratio": round(ir_after, 2),
            },
        ]
    )
    summary_df.to_csv(output_dir / "s6_smoteenn_summary.csv", index=False)

    print(summary_df.to_string(index=False))
    print(f"Waktu komputasi SMOTE-ENN : {resample_time:.4f} detik")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    labels = ["0: Normal", "1: Padat"]
    ymax = max(before_0, before_1, after_0, after_1) * 1.15

    bars_b = axes[0].bar(labels, [before_0, before_1], color=["#3b82f6", "#ef4444"], width=0.55)
    for b in bars_b:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}", ha="center", va="bottom", fontweight="bold")
    axes[0].set_title(f"Sebelum SMOTE-ENN (IR = {ir_before:.2f}:1)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Jumlah Sampel")
    axes[0].set_ylim(0, ymax)

    bars_a = axes[1].bar(labels, [after_0, after_1], color=["#3b82f6", "#ef4444"], width=0.55)
    for b in bars_a:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}", ha="center", va="bottom", fontweight="bold")
    axes[1].set_title(f"Sesudah SMOTE-ENN (IR = {ir_after:.2f}:1)", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0, ymax)

    plt.suptitle("Distribusi Kelas Data Latih Sebelum vs Sesudah SMOTE-ENN (Skenario 6: PCA + SMOTE-ENN)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "4.4_distribusi_kelas_smoteenn_s6.png", dpi=150, bbox_inches="tight")
    plt.close()

    return X_res, y_res, res_stats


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


def save_s6_plots(
    y_test: np.ndarray,
    y_test_prob: np.ndarray,
    history_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Simpan Confusion Matrix, Kurva ROC, dan Learning Curve untuk Skenario 6."""
    sns.set_theme(style="whitegrid")
    y_test_pred = (y_test_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_test_pred)

    # 1. Confusion Matrix S6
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
    ax.set_title("Confusion Matrix — Skenario 6 (PCA + SMOTE-ENN + CNN)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "4.5_confusion_matrix_s6.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Kurva ROC S6
    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    auc_val = roc_auc_score(y_test, y_test_prob)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(output_dir / "s6_roc_points.csv", index=False)

    plt.figure(figsize=(6.5, 5.2))
    plt.plot(fpr, tpr, color="#db2777", linewidth=2.2, label=f"S6 PCA + SMOTE-ENN (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.4, label="Random Classifier (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    plt.title("Kurva ROC — Skenario 6 (PCA + SMOTE-ENN + CNN)", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "4.6_roc_curve_s6.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Learning Curve S6
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(history_df["accuracy"], label="Training Accuracy", linewidth=2, color="#db2777")
    axes[0].plot(history_df["val_accuracy"], label="Validation Accuracy", linewidth=2, color="#f97316")
    axes[0].set_title("Accuracy Curve — Skenario 6 (PCA + SMOTE-ENN)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(history_df["loss"], label="Training Loss", linewidth=2, color="#db2777")
    axes[1].plot(history_df["val_loss"], label="Validation Loss", linewidth=2, color="#f97316")
    axes[1].set_title("Loss Curve — Skenario 6 (PCA + SMOTE-ENN)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_dir / "4.7_learning_curve_s6.png", dpi=150, bbox_inches="tight")
    plt.close()


def _load_scenario_row(csv_path: Path, label: str, n_features: int) -> dict | None:
    """Muat metrik uji dari file CSV evaluasi skenario lain jika tersedia."""
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path).set_index("Metrik")
    return {
        "Skenario": label,
        "Jumlah Fitur": n_features,
        "Akurasi": round(float(df.loc["Akurasi", "Data Uji"]), 4),
        "Presisi": round(float(df.loc["Presisi", "Data Uji"]), 4),
        "Recall": round(float(df.loc["Recall", "Data Uji"]), 4),
        "F1-Score": round(float(df.loc["F1-Score", "Data Uji"]), 4),
        "AUC": round(float(df.loc["AUC", "Data Uji"]), 4),
        "Waktu Train (s)": round(float(df.loc["Waktu Training (detik)", "Data Latih"]), 4),
        "Waktu Test (s)": round(float(df.loc["Waktu Testing (detik)", "Data Uji"]), 4),
    }


def compare_scenarios(
    s6_test_metrics: dict[str, float],
    s6_train_time: float,
    s6_test_time: float,
    n_features: int,
    k_components: int,
    output_dir: Path,
) -> None:
    """Bandingkan hasil Skenario 6 terhadap Skenario 1 (Baseline), S2 (PCA), dan S4 (SMOTE-ENN)."""
    rows = []
    specs = [
        (S1_OUTPUT_DIR / "s1_evaluasi_metrics.csv", "S1 Baseline (MinMaxScaler + CNN)", n_features, "#2563eb", S1_OUTPUT_DIR / "s1_roc_points.csv"),
        (S2_OUTPUT_DIR / "s2_evaluasi_metrics.csv", "S2 PCA (MinMaxScaler + PCA + CNN)", k_components, "#0d9488", S2_OUTPUT_DIR / "s2_roc_points.csv"),
        (S4_OUTPUT_DIR / "s4_evaluasi_metrics.csv", "S4 SMOTE-ENN (MinMaxScaler + SMOTE-ENN + CNN)", n_features, "#7c3aed", S4_OUTPUT_DIR / "s4_roc_points.csv"),
    ]

    available_for_plot = []
    for csv_path, label, feat_cnt, color, roc_path in specs:
        row = _load_scenario_row(csv_path, label, feat_cnt)
        if row is not None:
            rows.append(row)
            available_for_plot.append((row, color, roc_path))

    s6_row = {
        "Skenario": "S6 PCA + SMOTE-ENN (MinMaxScaler + PCA + SMOTE-ENN + CNN)",
        "Jumlah Fitur": k_components,
        "Akurasi": round(s6_test_metrics["Akurasi"], 4),
        "Presisi": round(s6_test_metrics["Presisi"], 4),
        "Recall": round(s6_test_metrics["Recall"], 4),
        "F1-Score": round(s6_test_metrics["F1-Score"], 4),
        "AUC": round(s6_test_metrics["AUC"], 4),
        "Waktu Train (s)": round(s6_train_time, 4),
        "Waktu Test (s)": round(s6_test_time, 4),
    }
    rows.append(s6_row)
    available_for_plot.append((s6_row, "#db2777", output_dir / "s6_roc_points.csv"))

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(output_dir / "s6_comparison_vs_s1_s2_s4.csv", index=False)

    print("\n" + "=" * 72)
    print("TAHAP 6: KOMPARASI SKENARIO 6 VS S1, S2, DAN S4")
    print("=" * 72)
    print(comp_df.to_string(index=False))

    # Hitung delta S6 terhadap S2 (efek SMOTE-ENN setelah PCA) & S4 (efek PCA sebelum SMOTE-ENN)
    delta_rows = []
    for row in rows[:-1]:
        short_name = row["Skenario"].split(" ")[0]
        delta_rows.append(
            {
                "Pasangan": f"S6 - {short_name}",
                "Delta_Akurasi": round(s6_row["Akurasi"] - row["Akurasi"], 4),
                "Delta_Presisi": round(s6_row["Presisi"] - row["Presisi"], 4),
                "Delta_Recall": round(s6_row["Recall"] - row["Recall"], 4),
                "Delta_F1_Score": round(s6_row["F1-Score"] - row["F1-Score"], 4),
                "Delta_AUC": round(s6_row["AUC"] - row["AUC"], 4),
                "Delta_Waktu_Train_s": round(s6_row["Waktu Train (s)"] - row["Waktu Train (s)"], 4),
                "Delta_Waktu_Test_s": round(s6_row["Waktu Test (s)"] - row["Waktu Test (s)"], 4),
            }
        )
    if delta_rows:
        delta_df = pd.DataFrame(delta_rows)
        delta_df.to_csv(output_dir / "delta_s6_comparison.csv", index=False)
        print("\n--- Selisih Kinerja (S6 dikurangi S1 / S2 / S4) ---")
        print(delta_df.to_string(index=False))

    # Plot perbandingan metrik gabungan
    sns.set_theme(style="whitegrid")
    metrics_names = ["Akurasi", "Presisi", "Recall", "F1-Score", "AUC"]
    x = np.arange(len(metrics_names))
    n_bars = len(available_for_plot)
    width = 0.8 / n_bars

    plt.figure(figsize=(11, 5.4))
    for i, (row, color, _) in enumerate(available_for_plot):
        vals = [row[m] for m in metrics_names]
        offset = (i - (n_bars - 1) / 2) * width
        short_lbl = row["Skenario"].split(" (")[0]
        bars = plt.bar(x + offset, vals, width, label=short_lbl, color=color)
        for b in bars:
            plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.xticks(x, metrics_names, fontsize=10.5)
    plt.ylim(0, 1.12)
    plt.ylabel("Skor Metrik", fontsize=11)
    plt.title("Perbandingan Metrik Data Uji: S1, S2, S4, dan S6 (PCA + SMOTE-ENN)", fontsize=12, fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "perbandingan_metrik_s1_s2_s4_s6.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot overlay ROC gabungan
    plt.figure(figsize=(7.0, 5.4))
    for row, color, roc_path in available_for_plot:
        if roc_path.exists():
            roc_df = pd.read_csv(roc_path)
            short_lbl = row["Skenario"].split(" (")[0]
            plt.plot(roc_df["fpr"], roc_df["tpr"], color=color, linewidth=2.0, label=f"{short_lbl} (AUC = {row['AUC']:.4f})")
    plt.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.3, label="Random (AUC = 0.5000)")
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate", fontsize=11)
    plt.title("Perbandingan Kurva ROC: S1, S2, S4, dan S6", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "perbandingan_roc_s1_s2_s4_s6.png", dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print_and_save_env_info(OUTPUT_DIR)

    # 1. Pra-pemrosesan & split 80:20 identik dengan S1, S2, S4
    data = prepare_dataset_b(output_dir=OUTPUT_DIR, save_artifacts=False)
    X_train_scaled = data["X_train_scaled"]
    X_test_scaled = data["X_test_scaled"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    n_features = data["n_features_after_encoding"]

    # Pisahkan 20% validation set asli sebelum PCA & SMOTE-ENN
    X_tr_sub, X_val_real, y_tr_sub, y_val_real = train_test_split(
        X_train_scaled,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    # 2. Ekstraksi Fitur PCA (fit HANYA pada subset training)
    X_tr_pca, X_val_pca, X_train_full_pca, X_test_pca, k_components, pca_time = run_pca_extraction(
        X_tr_sub=X_tr_sub,
        X_val_real=X_val_real,
        X_train_full=X_train_scaled,
        X_test_scaled=X_test_scaled,
        n_features=n_features,
        output_dir=OUTPUT_DIR,
        variance_threshold=0.95,
    )

    # 3. SMOTE-ENN pada ruang fitur PCA (HANYA subset training)
    X_tr_res, y_tr_res, res_stats = run_smote_enn(
        X_tr_pca=X_tr_pca,
        y_tr_sub=y_tr_sub,
        output_dir=OUTPUT_DIR,
    )

    # Reshape ke (n_samples, k_components, 1) untuk Conv1D
    X_tr_cnn = X_tr_res.reshape((X_tr_res.shape[0], k_components, 1))
    X_val_cnn = X_val_pca.reshape((X_val_pca.shape[0], k_components, 1))
    X_train_full_cnn = X_train_full_pca.reshape((X_train_full_pca.shape[0], k_components, 1))
    X_test_cnn = X_test_pca.reshape((X_test_pca.shape[0], k_components, 1))
    print(f"\nDimensi Masukan CNN Skenario 6 (PCA + SMOTE-ENN): X_train_res={X_tr_cnn.shape}, X_val={X_val_cnn.shape}, X_test={X_test_cnn.shape}")

    # 4. Pelatihan Model CNN Skenario 6 dengan Hyperparameter Terbaik Skenario 1
    best_params = load_best_hyperparams(S1_OUTPUT_DIR)

    print("\n" + "=" * 72)
    print("TAHAP 4: PELATIHAN MODEL SKENARIO 6 (PCA + SMOTE-ENN + CNN)")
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
    save_model_summary(model, OUTPUT_DIR, "model_summary_s6.txt")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    t_train_start = time.perf_counter()
    history = model.fit(
        X_tr_cnn,
        y_tr_res,
        validation_data=(X_val_cnn, y_val_real),
        epochs=100,
        batch_size=best_params["batch_size"],
        callbacks=[early_stop],
        verbose=2,
    )
    train_time = time.perf_counter() - t_train_start

    history_df = pd.DataFrame(history.history)
    history_df.index = range(1, len(history_df) + 1)
    history_df.index.name = "epoch"
    history_df.to_csv(OUTPUT_DIR / "s6_training_history.csv")

    model_path = OUTPUT_DIR / "cnn_s6_pca_smoteenn.keras"
    model.save(model_path)
    print(f"\nModel Skenario 6 disimpan ke : {model_path}")
    print(f"Epoch berjalan               : {len(history_df)} (early stopping patience=10)")
    print(f"Waktu Training CNN           : {train_time:.4f} detik")

    # 5. Evaluasi pada Data Latih (asli terproyeksi PCA) & Data Uji
    print("\n" + "=" * 72)
    print("TAHAP 5: EVALUASI SKENARIO 6 (DATA LATIH & DATA UJI)")
    print("=" * 72)

    y_train_prob = model.predict(X_train_full_cnn, batch_size=256, verbose=0).ravel()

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
    eval_table.to_csv(OUTPUT_DIR / "s6_evaluasi_metrics.csv", index=False)

    print("\n--- HASIL EVALUASI SKENARIO 6 (PCA + SMOTE-ENN + CNN) ---")
    print(eval_table.to_string(index=False))

    y_test_pred = (y_test_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_test_pred)
    tn, fp, fn, tp = cm.ravel()
    cls_report = classification_report(y_test, y_test_pred, target_names=["Normal (0)", "Padat (1)"], digits=4)

    target_status = "TERCAPAI" if test_metrics["Akurasi"] > 0.85 else "BELUM TERCAPAI"
    overfit_gap = (train_metrics["Akurasi"] - test_metrics["Akurasi"]) * 100

    report_lines = [
        "=== LAPORAN EVALUASI SKENARIO 6 (PCA + SMOTE-ENN + CNN) ===",
        f"Fitur Awal -> Komponen PCA : {n_features} -> {k_components} komponen (reduksi {(n_features - k_components)/n_features*100:.2f}%)",
        f"Bentuk Masukan CNN         : ({k_components}, 1)",
        f"Waktu Ekstraksi PCA        : {pca_time:.4f} detik",
        f"Sampel Train Sebelum       : {res_stats['before_total']:,} (0={res_stats['before_0']:,}, 1={res_stats['before_1']:,}, IR={res_stats['ir_before']}:1)",
        f"Sampel Train SMOTE-ENN     : {res_stats['after_total']:,} (0={res_stats['after_0']:,}, 1={res_stats['after_1']:,}, IR={res_stats['ir_after']}:1)",
        f"Waktu Resampling SMOTE-ENN : {res_stats['resample_time_s']:.4f} detik",
        f"Epoch Terakhir / Terbaik   : {len(history_df)} / {int(np.argmin(history_df['val_loss'])) + 1}",
        f"Waktu Training CNN         : {train_time:.4f} detik",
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
    write_text_file(OUTPUT_DIR, "s6_classification_report.txt", report_text)

    # 6. Simpan Visualisasi S6 & Komparasi S6 vs S1, S2, S4
    save_s6_plots(y_test, y_test_prob, history_df, OUTPUT_DIR)
    compare_scenarios(
        s6_test_metrics=test_metrics,
        s6_train_time=train_time,
        s6_test_time=test_time,
        n_features=n_features,
        k_components=k_components,
        output_dir=OUTPUT_DIR,
    )
    print(f"\nSeluruh artefak & grafik Skenario 6 tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
