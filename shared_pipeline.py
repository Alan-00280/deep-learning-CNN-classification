"""
Pipeline Pra-pemrosesan Bersama (Shared Preprocessing) — UAS Bagian II
Dataset B: Metro_Interstate_Traffic_Volume.csv

Menjamin konsistensi fitur, penanganan missing value/anomali, pembagian data
80:20 (stratified, random_state=42), dan normalisasi MinMaxScaler bebas data
leakage untuk seluruh skenario eksperimen (S1 s.d. S6).
"""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import Any

import imblearn
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT_DIR / "Metro_Interstate_Traffic_Volume.csv"
RANDOM_STATE = 42
TRAFFIC_CONGESTION_THRESHOLD = 5000  # >= 5000 kendaraan/jam = Padat (1), < 5000 = Normal (0)


def _safe_output_path(output_dir: Path, filename: str) -> Path:
    """Validasi jalur output agar tetap berada di dalam ROOT_DIR."""
    base_resolved = ROOT_DIR.resolve()
    target = (Path(output_dir).resolve() / Path(filename).name).resolve()
    if not target.is_relative_to(base_resolved):
        raise ValueError(f"Jalur output di luar workspace tidak diizinkan: {target}")
    return target


def write_text_file(output_dir: Path, filename: str, content: str) -> Path:
    """Simpan berkas teks secara aman di dalam workspace."""
    target = _safe_output_path(output_dir, filename)
    with target.open("w", encoding="utf-8") as f:
        f.write(content)
    return target


def print_and_save_env_info(output_dir: Path) -> dict[str, str]:
    """Cetak dan simpan informasi lingkungan komputasi & versi pustaka (Bab 3.1)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gpus = tf.config.list_physical_devices("GPU")
    info = {
        "OS / Platform": platform.platform(),
        "Processor": platform.processor() or "Unknown",
        "CPU Count": str(os.cpu_count() or "Unknown"),
        "Python": sys.version.split()[0],
        "TensorFlow / Keras": tf.__version__,
        "Scikit-learn": sklearn.__version__,
        "Imbalanced-learn": imblearn.__version__,
        "NumPy": np.__version__,
        "Pandas": pd.__version__,
        "Matplotlib": matplotlib.__version__,
        "Seaborn": sns.__version__,
        "Joblib": joblib.__version__,
        "GPU Devices": str([g.name for g in gpus]) if gpus else "None (CPU mode)",
    }

    lines = ["=== INFORMASI LINGKUNGAN & PUSTAKA (BAB 3.1) ==="]
    for key, val in info.items():
        lines.append(f"  {key:<22}: {val}")
    text = "\n".join(lines)
    print(text)
    write_text_file(output_dir, "env_info.txt", text)
    return info


def _build_attribute_table(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Susun ringkasan atribut Dataset B mentah untuk Tabel 3.1 laporan."""
    descriptions = {
        "holiday": "Hari libur nasional AS (NaN = hari biasa / None)",
        "temp": "Suhu rata-rata dalam satuan Kelvin",
        "rain_1h": "Curah hujan dalam 1 jam terakhir (mm)",
        "snow_1h": "Curah salju dalam 1 jam terakhir (mm)",
        "clouds_all": "Persentase tutupan awan (0-100%)",
        "weather_main": "Kategori utama kondisi cuaca",
        "weather_description": "Deskripsi rinci kondisi cuaca",
        "date_time": "Stempel waktu pengamatan per jam (CST)",
        "traffic_volume": "Volume lalu lintas per jam arah barat I-94 (target -> biner)",
    }
    rows = []
    for idx, col in enumerate(df_raw.columns, start=1):
        rows.append(
            {
                "No": idx,
                "Nama Fitur": col,
                "Tipe Data": str(df_raw[col].dtype),
                "Missing Mentah": int(df_raw[col].isnull().sum()),
                "Unique": int(df_raw[col].nunique(dropna=True)),
                "Keterangan": descriptions.get(col, "-"),
            }
        )
    return pd.DataFrame(rows)


def _save_eda_plots(
    df_before_clean: pd.DataFrame,
    df_after_clean: pd.DataFrame,
    y: pd.Series,
    output_dir: Path,
) -> None:
    """Simpan visualisasi EDA: distribusi kelas awal (Gambar 4.1), boxplot, & histogram."""
    sns.set_theme(style="whitegrid")

    # 1. Gambar 4.1: Distribusi Kelas Awal
    counts = y.value_counts().sort_index()
    total = len(y)
    labels = [f"0: Normal (<{TRAFFIC_CONGESTION_THRESHOLD})", f"1: Padat (>={TRAFFIC_CONGESTION_THRESHOLD})"]

    plt.figure(figsize=(7, 4.8))
    ax = sns.barplot(x=labels, y=counts.values, hue=labels, palette=["#3b82f6", "#ef4444"], legend=False)
    for bar, count in zip(ax.patches, counts.values):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.01,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    plt.title("Distribusi Kelas Awal Dataset B (Traffic Congestion)", fontsize=12, fontweight="bold")
    plt.xlabel("Kelas Target")
    plt.ylabel("Jumlah Sampel")
    plt.ylim(0, counts.max() * 1.18)
    plt.tight_layout()
    plt.savefig(output_dir / "4.1_distribusi_kelas_awal.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Boxplot Outlier Sebelum vs Sesudah Penanganan (temp, rain_1h, snow_1h, clouds_all)
    num_cols = ["temp", "rain_1h", "snow_1h", "clouds_all"]
    fig, axes = plt.subplots(2, len(num_cols), figsize=(15, 6.5))
    for i, col in enumerate(num_cols):
        sns.boxplot(x=df_before_clean[col], ax=axes[0, i], color="#f97316")
        axes[0, i].set_title(f"{col} (Sebelum)", fontsize=10)
        axes[0, i].set_xlabel("")

        sns.boxplot(x=df_after_clean[col], ax=axes[1, i], color="#10b981")
        axes[1, i].set_title(f"{col} (Sesudah)", fontsize=10)
        axes[1, i].set_xlabel("")
    plt.suptitle("Perbandingan Boxplot Fitur Numerik Sebelum vs Sesudah Pembersihan Anomali", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "4.1_boxplot_outlier.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Histogram Distribusi Fitur Numerik Utama + Traffic Volume
    hist_cols = ["temp", "clouds_all", "hour", "traffic_volume"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, col in zip(axes.ravel(), hist_cols):
        sns.histplot(df_after_clean[col], kde=True, bins=30, ax=ax, color="#2563eb")
        ax.set_title(f"Distribusi {col}", fontsize=10.5, fontweight="bold")
    axes[1, 1].axvline(
        TRAFFIC_CONGESTION_THRESHOLD,
        color="#dc2626",
        linestyle="--",
        linewidth=2,
        label=f"Ambang Kelas Padat = {TRAFFIC_CONGESTION_THRESHOLD}",
    )
    axes[1, 1].legend()
    plt.suptitle("Histogram & KDE Fitur Numerik Utama Dataset B", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "4.1_histogram_fitur.png", dpi=150, bbox_inches="tight")
    plt.close()


def prepare_dataset_b(
    output_dir: Path,
    dataset_path: Path = DATASET_PATH,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """
    Muat Dataset B, jalankan pembersihan data, rekayasa fitur waktu, encoding,
    split 80:20 (stratified), dan MinMaxScaler (fit hanya di data latih).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {dataset_path}")

    print("\n" + "=" * 72)
    print("TAHAP 1: PEMUATAN & PRA-PEMROSESAN DATASET B")
    print("=" * 72)

    df_raw = pd.read_csv(dataset_path)
    df_raw.columns = df_raw.columns.str.strip()
    print(f"Ukuran dataset mentah : {df_raw.shape[0]:,} baris x {df_raw.shape[1]} kolom")

    # Tabel 3.1 Atribut Dataset
    attr_df = _build_attribute_table(df_raw)
    if save_artifacts:
        attr_df.to_csv(output_dir / "dataset_attributes.csv", index=False)

    # Cek missing value mentah
    raw_nulls = df_raw.isnull().sum()
    n_dup = int(df_raw.duplicated().sum())
    n_temp_zero = int((df_raw["temp"] == 0.0).sum())
    n_rain_extreme = int((df_raw["rain_1h"] > 100.0).sum())

    print("\n--- Pengecekan Missing Value & Anomali Mentah ---")
    print(raw_nulls.to_string())
    print(f"Jumlah baris duplikat eksak    : {n_dup}")
    print(f"Anomali sensor temp == 0.0 K   : {n_temp_zero}")
    print(f"Anomali sensor rain_1h > 100   : {n_rain_extreme}")

    df_before_clean = df_raw.copy()
    df = df_raw.copy()

    # 1. Penanganan holiday NaN -> 'None' (bukan hari libur)
    df["holiday"] = df["holiday"].fillna("None").astype(str).str.strip()

    # 2. Normalisasi teks kategori cuaca
    df["weather_main"] = df["weather_main"].astype(str).str.strip()
    df["weather_description"] = df["weather_description"].astype(str).str.strip().str.lower()

    # 3. Hapus duplikat eksak
    df = df.drop_duplicates().reset_index(drop=True)

    # 4. Tangani anomali sensor fisik
    #    - temp == 0.0 K -> tandai NaN (akan diimputasi median train setelah split agar bebas leakage)
    df.loc[df["temp"] == 0.0, "temp"] = np.nan
    #    - rain_1h ekstrem (> 100 mm/jam, misal 9831.3 mm) -> tandai NaN (diimputasi/cap setelah split)
    rain_outlier_mask = df["rain_1h"] > 100.0
    df.loc[rain_outlier_mask, "rain_1h"] = np.nan

    # 5. Ekstraksi fitur temporal dari date_time
    dt = pd.to_datetime(df["date_time"], format="mixed")
    df["hour"] = dt.dt.hour
    df["dayofweek"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    # 6. Fitur biner hari libur & target klasifikasi biner
    df["is_holiday"] = (df["holiday"] != "None").astype(int)
    df["traffic_class"] = (df["traffic_volume"] >= TRAFFIC_CONGESTION_THRESHOLD).astype(int)

    # Simpan ringkasan missing value sebelum vs sesudah penanganan domain
    missing_report = pd.DataFrame(
        {
            "Kolom": df_raw.columns,
            "Missing_Mentah": [int(raw_nulls[c]) for c in df_raw.columns],
            "Missing_Setelah_Domain_Clean": [
                int(df[c].isnull().sum()) if c in df.columns else 0 for c in df_raw.columns
            ],
        }
    )
    if save_artifacts:
        missing_report.to_csv(output_dir / "missing_value_report.csv", index=False)

    # Distribusi kelas awal
    y = df["traffic_class"].copy()
    class_counts = y.value_counts().sort_index()
    c0, c1 = int(class_counts[0]), int(class_counts[1])
    imbalance_ratio = c0 / c1
    print("\n--- Distribusi Kelas Awal (traffic_class) ---")
    print(f"  Kelas 0 (Normal, < {TRAFFIC_CONGESTION_THRESHOLD})  : {c0:,} ({c0 / len(y) * 100:.2f}%)")
    print(f"  Kelas 1 (Padat,  >= {TRAFFIC_CONGESTION_THRESHOLD}) : {c1:,} ({c1 / len(y) * 100:.2f}%)")
    print(f"  Imbalance Ratio (IR)       : {imbalance_ratio:.2f} : 1")

    # 7. Pemilihan fitur & One-Hot Encoding (weather_main)
    numeric_and_temporal_cols = [
        "temp",
        "rain_1h",
        "snow_1h",
        "clouds_all",
        "is_holiday",
        "hour",
        "dayofweek",
        "month",
        "year",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
    ]
    X_base = df[numeric_and_temporal_cols + ["weather_main"]].copy()
    n_features_before_encoding = X_base.shape[1]
    X_encoded = pd.get_dummies(X_base, columns=["weather_main"], drop_first=True, dtype=float)
    feature_names = X_encoded.columns.tolist()
    n_features_after_encoding = len(feature_names)

    print(f"\nJumlah fitur sebelum encoding : {n_features_before_encoding}")
    print(f"Jumlah fitur setelah encoding : {n_features_after_encoding}")

    # 8. Split 80:20 stratified SEBELUM imputasi statistik & MinMaxScaler (Anti-Data Leakage)
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train_df = X_train_df.copy()
    X_test_df = X_test_df.copy()

    # Imputasi nilai NaN sensor (temp & rain_1h ekstrem) HANYA menggunakan statistik X_train
    temp_median_train = float(X_train_df["temp"].median())
    rain_median_train = float(X_train_df["rain_1h"].median())
    X_train_df["temp"] = X_train_df["temp"].fillna(temp_median_train)
    X_test_df["temp"] = X_test_df["temp"].fillna(temp_median_train)
    X_train_df["rain_1h"] = X_train_df["rain_1h"].fillna(rain_median_train)
    X_test_df["rain_1h"] = X_test_df["rain_1h"].fillna(rain_median_train)

    # Capping IQR pada temp menggunakan batas yang dipelajari HANYA dari X_train
    q1_temp = float(X_train_df["temp"].quantile(0.25))
    q3_temp = float(X_train_df["temp"].quantile(0.75))
    iqr_temp = q3_temp - q1_temp
    lower_temp = q1_temp - 1.5 * iqr_temp
    upper_temp = q3_temp + 1.5 * iqr_temp
    X_train_df["temp"] = X_train_df["temp"].clip(lower=lower_temp, upper=upper_temp)
    X_test_df["temp"] = X_test_df["temp"].clip(lower=lower_temp, upper=upper_temp)

    # Verifikasi 0 missing values
    if int(X_train_df.isnull().sum().sum()) != 0:
        raise ValueError("X_train masih mengandung NaN!")
    if int(X_test_df.isnull().sum().sum()) != 0:
        raise ValueError("X_test masih mengandung NaN!")

    # Lengkapi df_after_clean untuk visualisasi EDA
    df_after_clean = df.copy()
    df_after_clean["temp"] = df_after_clean["temp"].fillna(temp_median_train).clip(lower=lower_temp, upper=upper_temp)
    df_after_clean["rain_1h"] = df_after_clean["rain_1h"].fillna(rain_median_train)

    if save_artifacts:
        _save_eda_plots(df_before_clean, df_after_clean, y, output_dir)

    # 9. Normalisasi MinMaxScaler (fit HANYA pada X_train, transform pada X_test)
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_df.values)
    X_test_scaled = scaler.transform(X_test_df.values)

    print("\n--- Hasil Pembagian Data (80:20 Stratified) & MinMaxScaler ---")
    print(f"  X_train shape : {X_train_scaled.shape} | Kelas 0={(y_train == 0).sum():,}, Kelas 1={(y_train == 1).sum():,}")
    print(f"  X_test  shape : {X_test_scaled.shape} | Kelas 0={(y_test == 0).sum():,}, Kelas 1={(y_test == 1).sum():,}")
    print(f"  Rentang X_train_scaled : [{X_train_scaled.min():.4f}, {X_train_scaled.max():.4f}]")
    print(f"  Rentang X_test_scaled  : [{X_test_scaled.min():.4f}, {X_test_scaled.max():.4f}]")

    if save_artifacts:
        joblib.dump(scaler, output_dir / "scaler.pkl")

        # Simpan contoh 5 baris sebelum vs sesudah MinMaxScaler (untuk Subbab 4.1)
        sample_cols = ["temp", "rain_1h", "clouds_all", "hour", "dayofweek"]
        sample_idx = [feature_names.index(c) for c in sample_cols]
        before_sample = X_train_df[sample_cols].head(5).reset_index(drop=True)
        after_sample = pd.DataFrame(X_train_scaled[:5, sample_idx], columns=[f"{c}_scaled" for c in sample_cols])
        comparison_df = pd.concat([before_sample, after_sample], axis=1)
        comparison_df.to_csv(output_dir / "4.1_contoh_sebelum_sesudah_scaler.csv", index=False)

        summary_txt = "\n".join(
            [
                "=== RINGKASAN PRA-PEMROSESAN & PEMBAGIAN DATA (BAB 4.1) ===",
                f"Dataset Mentah             : {df_raw.shape[0]:,} baris x {df_raw.shape[1]} kolom",
                f"Duplikat Dihapus           : {n_dup}",
                f"Dataset Bersih             : {len(df):,} baris",
                f"holiday NaN -> 'None'      : {int(raw_nulls['holiday']):,} baris",
                f"Anomali temp==0 (imputasi) : {n_temp_zero} baris (median train = {temp_median_train:.2f} K)",
                f"Anomali rain_1h>100 (imp.) : {n_rain_extreme} baris (median train = {rain_median_train:.2f} mm)",
                f"Ambang Target Klasifikasi  : traffic_volume >= {TRAFFIC_CONGESTION_THRESHOLD}",
                f"Distribusi Kelas Awal      : Kelas 0 = {c0:,} ({c0/len(y)*100:.2f}%), Kelas 1 = {c1:,} ({c1/len(y)*100:.2f}%)",
                f"Imbalance Ratio (IR)       : {imbalance_ratio:.2f} : 1",
                f"Fitur Sebelum Encoding     : {n_features_before_encoding}",
                f"Fitur Setelah Encoding     : {n_features_after_encoding}",
                f"Split Train (80%)          : {X_train_scaled.shape} (0={(y_train==0).sum():,}, 1={(y_train==1).sum():,})",
                f"Split Test  (20%)          : {X_test_scaled.shape} (0={(y_test==0).sum():,}, 1={(y_test==1).sum():,})",
                f"Scaler                     : MinMaxScaler (fit HANYA pada X_train)",
            ]
        )
        write_text_file(output_dir, "4.1_missing_dan_split.txt", summary_txt)

    return {
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "feature_names": feature_names,
        "n_raw_rows": int(df_raw.shape[0]),
        "n_raw_cols": int(df_raw.shape[1]),
        "n_clean_rows": int(len(df)),
        "n_features_before_encoding": int(n_features_before_encoding),
        "n_features_after_encoding": int(n_features_after_encoding),
        "scaler": scaler,
    }
