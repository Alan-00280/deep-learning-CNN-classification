"""Skenario 5 — MinMaxScaler + PCA + SMOTE + CNN 1D.

Gunakan --report-only untuk membuat ulang laporan dari prediksi tersimpan.
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, Input, MaxPooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCENARIO_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCENARIO_DIR.parent
OUTPUT_DIR = SCENARIO_DIR / "output"
PARAMS_PATH = ROOT_DIR / "scenario-1/output/best_hyperparams.json"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared_pipeline import RANDOM_STATE, prepare_dataset_b, print_and_save_env_info


def load_params():
    if PARAMS_PATH.exists():
        params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
        return params, "best_hyperparams.json"

    print("Hasil sementara. Menggunakan konfigurasi trial pertama S1.")
    return {
        "filters": 64,
        "kernel_size": 3,
        "dense_units": 64,
        "dropout_rate": 0.3,
        "learning_rate": 0.001,
        "batch_size": 64,
    }, "Trial 1 S1 (sementara)"


def prepare_features(data, output):
    # Sisihkan validasi sebelum PCA dan pembuatan sampel sintetis.
    train, val, y_train, y_val = train_test_split(
        data["X_train_scaled"],
        data["y_train"],
        test_size=0.2,
        stratify=data["y_train"],
        random_state=RANDOM_STATE,
    )
    test = data["X_test_scaled"]
    pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
    train = pca.fit_transform(train)
    val = pca.transform(val)
    test = pca.transform(test)
    joblib.dump(pca, output / "pca.pkl")
    ratios = pca.explained_variance_ratio_
    pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(len(ratios))],
        "explained_variance_ratio": ratios,
        "cumulative_explained_variance_ratio": ratios.cumsum(),
    }).to_csv(output / "s5_pca_explained_variance.csv", index=False)
    print(f"PCA mempertahankan {ratios.sum():.2%} varians.")

    smote = SMOTE(random_state=RANDOM_STATE)
    balanced, labels = smote.fit_resample(train, y_train)
    counts = pd.DataFrame({
        "Kelas": ["Normal", "Padat"],
        "Sebelum SMOTE": np.bincount(y_train),
        "Sesudah SMOTE": np.bincount(labels),
    })
    counts.to_csv(output / "s5_distribusi_kelas.csv", index=False)
    print(counts.to_string(index=False))

    # Conv1D menerima satu kanal per fitur.
    return (
        (balanced[..., None], labels),
        (val[..., None], y_val),
        (train[..., None], y_train),
        (test[..., None], data["y_test"]),
    )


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


def save_report(output: Path, tag: str):
    meta = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    title = f"{tag.upper()} — PCA + SMOTE + CNN"
    curves = pd.read_csv(output / f"{tag}_training_history.csv", index_col="epoch")
    table = pd.read_csv(output / f"{tag}_evaluasi_metrics.csv", index_col="Metrik")
    accuracy = table.loc["Akurasi", "Data Uji"]
    status = "TERCAPAI" if accuracy > 0.85 else "BELUM TERCAPAI"
    scores = pd.read_csv(output / f"{tag}_prediksi.csv")
    actual = scores["actual"]
    probability = scores["probability"]
    predicted = (probability >= 0.5).astype(int)
    classes = ["Normal", "Padat"]
    report = classification_report(
        actual, predicted, target_names=classes, digits=4, zero_division=0
    )
    (output / f"{tag}_classification_report.txt").write_text(
        f"{title}\n"
        f"Parameter         {meta['parameter_source']}\n"
        f"Fitur masukan     {meta['cnn_features']}\n"
        f"Epoch terbaik     {curves['val_loss'].idxmin()} dari {len(curves)}\n"
        f"Waktu training    {table.loc['Waktu Training (detik)', 'Data Latih']:.4f} s\n"
        f"Waktu testing     {table.loc['Waktu Testing (detik)', 'Data Uji']:.4f} s\n"
        f"Akurasi uji       {accuracy:.2%} (target > 85% {status})\n\n{report}",
        encoding="utf-8",
    )
    fpr, tpr, _ = roc_curve(actual, probability)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(
        output / f"{tag}_roc_points.csv", index=False
    )

    def save(fig, name):
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(output / f"{tag}_{name}.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        actual, predicted, display_labels=classes, cmap="Blues", ax=ax
    )
    ax.set(xlabel="Prediksi", ylabel="Aktual")
    save(fig, "confusion_matrix")

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(actual, probability, name=tag.upper(), ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    save(fig, "roc_curve")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(curves.index, curves[metric], label="Latih")
        ax.plot(curves.index, curves[f"val_{metric}"], label="Validasi")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.legend()
    save(fig, "learning_curve")

    counts = pd.read_csv(output / f"{tag}_distribusi_kelas.csv", index_col="Kelas")
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot.bar(ax=ax, rot=0, color=["#2563eb", "#0d9488"])
    for bars in ax.containers:
        ax.bar_label(bars)
    ax.set(ylabel="Jumlah sampel latih", ylim=(0, counts.max().max() * 1.35))
    save(fig, "distribusi_kelas")


def verify_params(output, best):
    """Pertahankan asal parameter dan periksa nilainya sebelum memperbarui laporan."""
    path = output / "metadata.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    keys = ("filters", "kernel_size", "dense_units", "dropout_rate",
            "learning_rate", "batch_size")
    if any(meta["parameters"][key] != best[key] for key in keys):
        raise ValueError(f"Parameter di {output} berbeda dari hasil tuning S1.")
    meta.setdefault("original_parameter_source", meta["parameter_source"])
    meta["parameter_source"] = f"Terverifikasi dengan S1 (trial {best['best_trial']})"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


METRICS = ["Akurasi", "Presisi", "Recall", "F1-Score", "AUC"]


def compare_scenarios():
    """Perbarui laporan menggunakan hasil tersimpan tanpa melatih ulang."""
    for n in (1, 3, 5):
        folder = ROOT_DIR / f"scenario-{n}/output"
        files = [f"s{n}_evaluasi_metrics.csv", f"s{n}_roc_points.csv"]
        if n != 1:
            files.append("metadata.json")
        if not all((folder / name).is_file() for name in files):
            print(f"Output S{n} belum lengkap. Perbandingan dilewati.")
            return

    rows = {}
    fig, ax = plt.subplots(figsize=(7, 5))
    for n in (1, 3, 5):
        output = ROOT_DIR / f"scenario-{n}/output"
        tag = f"s{n}"
        table = pd.read_csv(output / f"{tag}_evaluasi_metrics.csv", index_col="Metrik")
        rows[tag.upper()] = {
            **table.loc[METRICS, "Data Uji"].to_dict(),
            "Waktu Train (s)": table.loc["Waktu Training (detik)", "Data Latih"],
            "Waktu Test (s)": table.loc["Waktu Testing (detik)", "Data Uji"],
        }
        roc = pd.read_csv(output / f"{tag}_roc_points.csv")
        ax.plot(roc.fpr, roc.tpr, label=f"S{n} (AUC {rows[tag.upper()]['AUC']:.4f})")

    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC data uji")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "perbandingan_roc_s1_s3_s5.png", dpi=150)
    plt.close(fig)

    comparison = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Skenario")
    comparison.to_csv(OUTPUT_DIR / "s1_vs_s3_vs_s5_comparison.csv")
    pair = []
    for n in (3, 5):
        path = ROOT_DIR / f"scenario-{n}/output/metadata.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        pair.append({
            "Skenario": f"S{n}",
            "Parameter": meta["parameter_source"],
            "Jumlah Fitur": meta["cnn_features"],
            **comparison.loc[f"S{n}", METRICS].to_dict(),
            "Waktu Training (detik)": comparison.loc[f"S{n}", "Waktu Train (s)"],
            "Waktu Testing (detik)": comparison.loc[f"S{n}", "Waktu Test (s)"],
        })
    pd.DataFrame(pair).to_csv(OUTPUT_DIR / "s3_vs_s5_comparison.csv", index=False)
    print(comparison.round(4))
    ax = comparison[METRICS].T.plot.bar(
        figsize=(11, 5), rot=0, color=["#334155", "#0d9488", "#2563eb"], width=0.8
    )
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=3)
    ax.set(ylim=(0, 1.18), title="Kinerja klasifikasi pada data uji")
    ax.legend(ncols=3, loc="upper center")
    ax.figure.tight_layout()
    ax.figure.savefig(OUTPUT_DIR / "perbandingan_metrik_s1_s3_s5.png", dpi=150)
    plt.close(ax.figure)


def train_and_evaluate(output: Path):
    """Latih model dan simpan prediksi sebelum membuat grafik."""
    print_and_save_env_info(output)
    params, source = load_params()
    data = prepare_dataset_b(output, save_artifacts=False)
    fit, validation, train, test = prepare_features(data, output)
    joblib.dump(data["scaler"], output / "scaler.pkl")
    metadata = {
        "scenario": 5,
        "parameter_source": source,
        "parameters": params,
        "feature_names": data["feature_names"],
        "cnn_features": fit[0].shape[1],
        "random_state": RANDOM_STATE,
        "validation_size": len(validation[1]),
        "test_size": len(test[1]),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = build_cnn_model(
        input_shape=fit[0].shape[1:],
        filters=params["filters"],
        kernel_size=params["kernel_size"],
        dense_units=params["dense_units"],
        dropout_rate=params["dropout_rate"],
        learning_rate=params["learning_rate"],
    )
    with (output / "model_summary_s5.txt").open("w") as summary:
        model.summary(print_fn=lambda line: print(line, file=summary))

    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    start = perf_counter()
    history = model.fit(
        *fit,
        validation_data=validation,
        epochs=100,
        batch_size=params["batch_size"],
        callbacks=[stop],
        verbose=2,
    )
    train_time = perf_counter() - start
    model.save(output / "cnn_s5.keras")
    curves = pd.DataFrame(history.history)
    curves.index += 1
    curves.to_csv(output / "s5_training_history.csv", index_label="epoch")

    # Evaluasi latih hanya memakai observasi asli.
    train_prob = model.predict(train[0], batch_size=256, verbose=0).ravel()
    start = perf_counter()
    test_prob = model.predict(test[0], batch_size=256, verbose=0).ravel()
    test_time = perf_counter() - start
    table = pd.DataFrame({
        "Data Latih": compute_classification_metrics(train[1], train_prob),
        "Data Uji": compute_classification_metrics(test[1], test_prob),
    })
    table.loc["Waktu Training (detik)"] = [train_time, np.nan]
    table.loc["Waktu Testing (detik)"] = [np.nan, test_time]
    table.to_csv(output / "s5_evaluasi_metrics.csv", index_label="Metrik")
    print(source, table.round(4), sep="\n")
    pd.DataFrame({"actual": test[1], "probability": test_prob}).to_csv(
        output / "s5_prediksi.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-only", action="store_true", help="Buat laporan tanpa training ulang."
    )
    args = parser.parse_args()

    if not args.report_only:
        train_and_evaluate(OUTPUT_DIR)

    if PARAMS_PATH.exists():
        best = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
        verify_params(OUTPUT_DIR, best)
    save_report(OUTPUT_DIR, "s5")
    compare_scenarios()


if __name__ == "__main__":
    main()
