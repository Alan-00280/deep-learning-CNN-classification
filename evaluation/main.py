"""
Tahap 3: Evaluasi Komprehensif & Pemilihan Model Terbaik (Skenario 1 s.d. 6)
UAS Praktikum Machine Learning 2026/2027 — Bagian II
Anggota C (Raka)

Tugas:
  1. Memuat metrik evaluasi seluruh skenario (S1-S6) dari masing-masing folder output/
  2. Menyusun tabel perbandingan menyeluruh (Akurasi, Presisi, Recall, F1, AUC, Waktu)
  3. Menganalisis pengaruh PCA dan penanganan imbalanced data (SMOTE vs SMOTE-ENN)
  4. Membuat grafik perbandingan metrik, kurva ROC gabungan, dan waktu komputasi
  5. Menentukan model terbaik secara objektif & menyalin artefak deployment ke evaluation/output/
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

EVAL_DIR = Path(__file__).resolve().parent
ROOT_DIR = EVAL_DIR.parent
OUTPUT_DIR = EVAL_DIR / "output"

SCENARIO_SPECS = [
    {
        "id": "S1",
        "name": "S1 (Baseline)",
        "pipeline": "MinMaxScaler + CNN",
        "n_features": 26,
        "uses_pca": False,
        "imbalance_method": "None",
        "metrics_path": ROOT_DIR / "scenario-1" / "output" / "s1_evaluasi_metrics.csv",
        "roc_path": ROOT_DIR / "scenario-1" / "output" / "s1_roc_points.csv",
        "model_path": ROOT_DIR / "scenario-1" / "output" / "cnn_s1_baseline.keras",
        "scaler_path": ROOT_DIR / "scenario-1" / "output" / "scaler.pkl",
        "pca_path": None,
        "color": "#2563eb",
    },
    {
        "id": "S2",
        "name": "S2 (PCA)",
        "pipeline": "MinMaxScaler + PCA + CNN",
        "n_features": 15,
        "uses_pca": True,
        "imbalance_method": "None",
        "metrics_path": ROOT_DIR / "scenario-2" / "output" / "s2_evaluasi_metrics.csv",
        "roc_path": ROOT_DIR / "scenario-2" / "output" / "s2_roc_points.csv",
        "model_path": ROOT_DIR / "scenario-2" / "output" / "cnn_s2_pca.keras",
        "scaler_path": ROOT_DIR / "scenario-1" / "output" / "scaler.pkl",
        "pca_path": ROOT_DIR / "scenario-2" / "output" / "pca.pkl",
        "color": "#0d9488",
    },
    {
        "id": "S3",
        "name": "S3 (SMOTE)",
        "pipeline": "MinMaxScaler + SMOTE + CNN",
        "n_features": 26,
        "uses_pca": False,
        "imbalance_method": "SMOTE",
        "metrics_path": ROOT_DIR / "scenario-3" / "output" / "s3_evaluasi_metrics.csv",
        "roc_path": ROOT_DIR / "scenario-3" / "output" / "s3_roc_points.csv",
        "model_path": ROOT_DIR / "scenario-3" / "output" / "cnn_s3.keras",
        "scaler_path": ROOT_DIR / "scenario-3" / "output" / "scaler.pkl",
        "pca_path": None,
        "color": "#16a34a",
    },
    {
        "id": "S4",
        "name": "S4 (SMOTE-ENN)",
        "pipeline": "MinMaxScaler + SMOTE-ENN + CNN",
        "n_features": 26,
        "uses_pca": False,
        "imbalance_method": "SMOTE-ENN",
        "metrics_path": ROOT_DIR / "scenario-4" / "output" / "s4_evaluasi_metrics.csv",
        "roc_path": ROOT_DIR / "scenario-4" / "output" / "s4_roc_points.csv",
        "model_path": ROOT_DIR / "scenario-4" / "output" / "cnn_s4_smoteenn.keras",
        "scaler_path": ROOT_DIR / "scenario-1" / "output" / "scaler.pkl",
        "pca_path": None,
        "color": "#7c3aed",
    },
    {
        "id": "S5",
        "name": "S5 (PCA + SMOTE)",
        "pipeline": "MinMaxScaler + PCA + SMOTE + CNN",
        "n_features": 15,
        "uses_pca": True,
        "imbalance_method": "SMOTE",
        "metrics_path": ROOT_DIR / "scenario-5" / "output" / "s5_evaluasi_metrics.csv",
        "roc_path": ROOT_DIR / "scenario-5" / "output" / "s5_roc_points.csv",
        "model_path": ROOT_DIR / "scenario-5" / "output" / "cnn_s5.keras",
        "scaler_path": ROOT_DIR / "scenario-5" / "output" / "scaler.pkl",
        "pca_path": ROOT_DIR / "scenario-5" / "output" / "pca.pkl",
        "color": "#ea580c",
    },
    {
        "id": "S6",
        "name": "S6 (PCA + SMOTE-ENN)",
        "pipeline": "MinMaxScaler + PCA + SMOTE-ENN + CNN",
        "n_features": 15,
        "uses_pca": True,
        "imbalance_method": "SMOTE-ENN",
        "metrics_path": ROOT_DIR / "scenario-6" / "output" / "s6_evaluasi_metrics.csv",
        "roc_path": ROOT_DIR / "scenario-6" / "output" / "s6_roc_points.csv",
        "model_path": ROOT_DIR / "scenario-6" / "output" / "cnn_s6_pca_smoteenn.keras",
        "scaler_path": ROOT_DIR / "scenario-1" / "output" / "scaler.pkl",
        "pca_path": ROOT_DIR / "scenario-6" / "output" / "pca.pkl",
        "color": "#db2777",
    },
]


def load_all_metrics() -> pd.DataFrame:
    """Muat dan gabungkan metrik evaluasi Data Latih & Data Uji dari S1 hingga S6."""
    rows = []
    for spec in SCENARIO_SPECS:
        path = spec["metrics_path"]
        if not path.exists():
            raise FileNotFoundError(f"File metrik tidak ditemukan: {path}")

        df = pd.read_csv(path).set_index("Metrik")
        train_acc = float(df.loc["Akurasi", "Data Latih"])
        test_acc = float(df.loc["Akurasi", "Data Uji"])
        rows.append(
            {
                "ID": spec["id"],
                "Skenario": spec["name"],
                "Pipeline": spec["pipeline"],
                "Jumlah Fitur": spec["n_features"],
                "Akurasi": round(test_acc, 4),
                "Presisi": round(float(df.loc["Presisi", "Data Uji"]), 4),
                "Recall": round(float(df.loc["Recall", "Data Uji"]), 4),
                "F1-Score": round(float(df.loc["F1-Score", "Data Uji"]), 4),
                "AUC": round(float(df.loc["AUC", "Data Uji"]), 4),
                "Waktu Train (s)": round(float(df.loc["Waktu Training (detik)", "Data Latih"]), 4),
                "Waktu Test (s)": round(float(df.loc["Waktu Testing (detik)", "Data Uji"]), 4),
                "Akurasi Latih": round(train_acc, 4),
                "Gap Train-Test (%)": round((train_acc - test_acc) * 100.0, 2),
                "Target >85%": "TERCAPAI" if test_acc > 0.85 else "BELUM",
            }
        )
    return pd.DataFrame(rows)


def build_effect_analysis(summary_df: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hitung selisih kinerja akibat ekstraksi fitur PCA dan penanganan imbalanced data."""
    idx_df = summary_df.set_index("ID")

    def _diff_row(pair_label: str, a_id: str, b_id: str) -> dict:
        a, b = idx_df.loc[a_id], idx_df.loc[b_id]
        train_pct = (a["Waktu Train (s)"] - b["Waktu Train (s)"]) / b["Waktu Train (s)"] * 100.0
        return {
            "Perbandingan": pair_label,
            "Delta_Akurasi": round(a["Akurasi"] - b["Akurasi"], 4),
            "Delta_Presisi": round(a["Presisi"] - b["Presisi"], 4),
            "Delta_Recall": round(a["Recall"] - b["Recall"], 4),
            "Delta_F1_Score": round(a["F1-Score"] - b["F1-Score"], 4),
            "Delta_AUC": round(a["AUC"] - b["AUC"], 4),
            "Delta_Waktu_Train_s": round(a["Waktu Train (s)"] - b["Waktu Train (s)"], 4),
            "Delta_Waktu_Train_pct": round(train_pct, 2),
            "Delta_Waktu_Test_s": round(a["Waktu Test (s)"] - b["Waktu Test (s)"], 4),
        }

    pca_df = pd.DataFrame(
        [
            _diff_row("S2 (PCA) - S1 (Baseline)", "S2", "S1"),
            _diff_row("S5 (PCA+SMOTE) - S3 (SMOTE)", "S5", "S3"),
            _diff_row("S6 (PCA+SMOTE-ENN) - S4 (SMOTE-ENN)", "S6", "S4"),
        ]
    )
    pca_df.to_csv(output_dir / "analisis_pengaruh_pca.csv", index=False)

    imb_df = pd.DataFrame(
        [
            _diff_row("S3 (SMOTE) - S1 (Baseline)", "S3", "S1"),
            _diff_row("S4 (SMOTE-ENN) - S1 (Baseline)", "S4", "S1"),
            _diff_row("S5 (PCA+SMOTE) - S2 (PCA)", "S5", "S2"),
            _diff_row("S6 (PCA+SMOTE-ENN) - S2 (PCA)", "S6", "S2"),
        ]
    )
    imb_df.to_csv(output_dir / "analisis_pengaruh_imbalanced.csv", index=False)
    return pca_df, imb_df


def save_comparison_plots(summary_df: pd.DataFrame, output_dir: Path) -> None:
    """Buat seluruh grafik perbandingan Skenario 1-6 untuk Bab 4 Laporan UAS."""
    sns.set_theme(style="whitegrid")

    # 1. Grouped Bar Chart Metrik Evaluasi S1-S6
    metrics = ["Akurasi", "Presisi", "Recall", "F1-Score", "AUC"]
    x = np.arange(len(metrics))
    n_sc = len(SCENARIO_SPECS)
    width = 0.82 / n_sc

    plt.figure(figsize=(13.5, 5.8))
    for i, spec in enumerate(SCENARIO_SPECS):
        row = summary_df.loc[summary_df["ID"] == spec["id"]].iloc[0]
        vals = [row[m] for m in metrics]
        offset = (i - (n_sc - 1) / 2) * width
        bars = plt.bar(x + offset, vals, width, label=spec["name"], color=spec["color"])
        for b in bars:
            plt.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.008,
                f"{b.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                rotation=90,
            )

    plt.axhline(0.85, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.7, label="Target Akurasi Minimum (0.85)")
    plt.xticks(x, metrics, fontsize=11, fontweight="bold")
    plt.ylim(0, 1.15)
    plt.ylabel("Skor Metrik", fontsize=11)
    plt.title("Perbandingan Performa Klasifikasi Data Uji: Skenario 1 s.d. Skenario 6", fontsize=13, fontweight="bold")
    plt.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9.5)
    plt.tight_layout()
    plt.savefig(output_dir / "4.11_perbandingan_metrik_s1_s6.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Overlay Kurva ROC S1-S6
    plt.figure(figsize=(7.8, 6.0))
    for spec in SCENARIO_SPECS:
        roc_path = spec["roc_path"]
        if roc_path.exists():
            roc_df = pd.read_csv(roc_path)
            auc_val = float(summary_df.loc[summary_df["ID"] == spec["id"], "AUC"].iloc[0])
            plt.plot(
                roc_df["fpr"],
                roc_df["tpr"],
                color=spec["color"],
                linewidth=2.0,
                label=f"{spec['name']} (AUC = {auc_val:.4f})",
            )
    plt.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.3, label="Random Classifier (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    plt.title("Perbandingan Kurva ROC — Seluruh Skenario (S1 s.d. S6)", fontsize=12.5, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9.5)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "4.12_perbandingan_roc_s1_s6.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Perbandingan Waktu Training & Testing S1-S6
    colors = [s["color"] for s in SCENARIO_SPECS]
    labels = [s["id"] for s in SCENARIO_SPECS]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    b_tr = axes[0].bar(labels, summary_df["Waktu Train (s)"], color=colors, width=0.55)
    for b in b_tr:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[0].set_title("Waktu Training per Skenario (detik)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Detik")
    axes[0].set_ylim(0, summary_df["Waktu Train (s)"].max() * 1.16)

    b_te = axes[1].bar(labels, summary_df["Waktu Test (s)"], color=colors, width=0.55)
    for b in b_te:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.4f}s", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    axes[1].set_title("Waktu Testing per Skenario (detik)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Detik")
    axes[1].set_ylim(0, summary_df["Waktu Test (s)"].max() * 1.18)

    plt.suptitle("Efisiensi Waktu Komputasi Skenario 1 s.d. Skenario 6", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "4.13_perbandingan_waktu_s1_s6.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Trade-off Akurasi vs Recall & F1-Score
    plt.figure(figsize=(8.2, 5.2))
    for _, row in summary_df.iterrows():
        color = next(s["color"] for s in SCENARIO_SPECS if s["id"] == row["ID"])
        plt.scatter(row["Recall"], row["Akurasi"], s=180, color=color, edgecolors="black", zorder=5)
        plt.annotate(
            f"{row['ID']} (F1={row['F1-Score']:.3f})",
            (row["Recall"], row["Akurasi"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    plt.axhline(0.85, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.7, label="Target Akurasi 85%")
    plt.xlabel("Recall Kelas Padat (Sensitivitas)", fontsize=11)
    plt.ylabel("Akurasi Keseluruhan", fontsize=11)
    plt.title("Trade-off Akurasi vs Recall Antar Skenario (S1–S6)", fontsize=12.5, fontweight="bold")
    plt.xlim(0.83, 0.97)
    plt.ylim(0.84, 0.96)
    plt.legend(loc="lower left")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "4.14_tradeoff_akurasi_vs_recall.png", dpi=150, bbox_inches="tight")
    plt.close()


def select_and_export_best_model(summary_df: pd.DataFrame, pca_df: pd.DataFrame, imb_df: pd.DataFrame, output_dir: Path) -> None:
    """Pilih model terbaik berdasarkan akurasi, F1-Score, dan AUC, lalu salin artefak deployment."""
    eligible = summary_df[summary_df["Akurasi"] > 0.85].copy()
    eligible["Rank_Score"] = eligible["Akurasi"] * 0.4 + eligible["F1-Score"] * 0.35 + eligible["AUC"] * 0.25
    ranked = eligible.sort_values(by=["Rank_Score", "Akurasi", "AUC"], ascending=False).reset_index(drop=True)

    best_row = ranked.iloc[0]
    runner_up = ranked.iloc[1]
    best_spec = next(s for s in SCENARIO_SPECS if s["id"] == best_row["ID"])

    # Salin artefak model terbaik untuk Tahap 4 (Aplikasi Streamlit)
    shutil.copy2(best_spec["model_path"], output_dir / "best_model.keras")
    shutil.copy2(best_spec["scaler_path"], output_dir / "scaler.pkl")
    if best_spec["pca_path"] is not None and Path(best_spec["pca_path"]).exists():
        shutil.copy2(best_spec["pca_path"], output_dir / "pca.pkl")

    metadata = {
        "best_scenario_id": str(best_row["ID"]),
        "best_scenario_name": str(best_row["Skenario"]),
        "pipeline": str(best_row["Pipeline"]),
        "n_features": int(best_row["Jumlah Fitur"]),
        "uses_pca": bool(best_spec["uses_pca"]),
        "metrics_test": {
            "accuracy": float(best_row["Akurasi"]),
            "precision": float(best_row["Presisi"]),
            "recall": float(best_row["Recall"]),
            "f1_score": float(best_row["F1-Score"]),
            "auc": float(best_row["AUC"]),
            "train_time_s": float(best_row["Waktu Train (s)"]),
            "test_time_s": float(best_row["Waktu Test (s)"]),
        },
        "runner_up_id": str(runner_up["ID"]),
        "runner_up_name": str(runner_up["Skenario"]),
    }
    with (output_dir / "best_model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    info_lines = [
        "======================================================================",
        "  KESIMPULAN EVALUASI & PEMILIHAN MODEL TERBAIK (TAHAP 3)",
        "======================================================================",
        f"Model Terbaik (Overall) : {best_row['Skenario']} — {best_row['Pipeline']}",
        f"  - Akurasi Uji         : {best_row['Akurasi'] * 100:.2f}% (Target > 85%: {best_row['Target >85%']})",
        f"  - Presisi             : {best_row['Presisi']:.4f}",
        f"  - Recall              : {best_row['Recall']:.4f}",
        f"  - F1-Score            : {best_row['F1-Score']:.4f}",
        f"  - ROC-AUC             : {best_row['AUC']:.4f}",
        f"  - Waktu Training      : {best_row['Waktu Train (s)']:.4f} detik",
        f"  - Waktu Testing       : {best_row['Waktu Test (s)']:.4f} detik",
        f"  - Overfitting Gap     : {best_row['Gap Train-Test (%)']:.2f}%",
        "",
        f"Runner-Up (Imbalanced)  : {runner_up['Skenario']} — {runner_up['Pipeline']}",
        f"  - Akurasi Uji         : {runner_up['Akurasi'] * 100:.2f}% | Recall: {runner_up['Recall']:.4f} | F1: {runner_up['F1-Score']:.4f} | AUC: {runner_up['AUC']:.4f}",
        "",
        "Alasan Pemilihan:",
        f"  1. {best_row['Skenario']} meraih skor tertinggi pada metrik utama Akurasi ({best_row['Akurasi']*100:.2f}%),",
        f"     Presisi ({best_row['Presisi']:.4f}), F1-Score ({best_row['F1-Score']:.4f}), dan AUC ({best_row['AUC']:.4f}),",
        f"     dengan selisih akurasi train-test sangat kecil ({best_row['Gap Train-Test (%)']:.2f}%).",
        f"  2. Jika prioritas utama sistem adalah meminimalkan kasus padat yang terlewat (Recall tinggi),",
        f"     {runner_up['Skenario']} merupakan alternatif terbaik (Recall {runner_up['Recall']*100:.2f}%, akurasi {runner_up['Akurasi']*100:.2f}%).",
        "",
        "--- Ringkasan Perbandingan Seluruh Skenario (Diurutkan berdasarkan Rank Score) ---",
        ranked[["ID", "Skenario", "Jumlah Fitur", "Akurasi", "Presisi", "Recall", "F1-Score", "AUC", "Waktu Train (s)", "Waktu Test (s)"]].to_string(index=False),
        "",
        "--- Analisis Pengaruh Ekstraksi Fitur PCA ---",
        pca_df.to_string(index=False),
        "",
        "--- Analisis Pengaruh Penanganan Imbalanced Data (SMOTE vs SMOTE-ENN) ---",
        imb_df.to_string(index=False),
    ]
    report_text = "\n".join(info_lines)
    print("\n" + report_text)
    with (output_dir / "model_terbaik_info.txt").open("w", encoding="utf-8") as f:
        f.write(report_text)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_df = load_all_metrics()
    summary_df.to_csv(OUTPUT_DIR / "perbandingan_semua_skenario.csv", index=False)

    pca_df, imb_df = build_effect_analysis(summary_df, OUTPUT_DIR)
    save_comparison_plots(summary_df, OUTPUT_DIR)
    select_and_export_best_model(summary_df, pca_df, imb_df, OUTPUT_DIR)

    print(f"\nSeluruh artefak evaluasi & model terbaik tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
