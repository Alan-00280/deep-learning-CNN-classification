"""Simulasi kepadatan I-94 dengan model pilihan dari evaluasi kelompok."""

import base64
import json
from datetime import date
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from traffic import WEATHER, hourly_features, hourly_scores

OUTPUT = Path(__file__).resolve().parents[1] / "evaluation/output"
METRICS = ["Akurasi", "Presisi", "Recall", "F1-Score", "AUC"]
DAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


@st.cache_resource(show_spinner="Memuat model CNN…")
def load_model(files):
    from tensorflow import keras

    # Waktu modifikasi dalam kunci cache ikut berubah saat model diekspor ulang.
    paths = [path for path, _ in files]
    model = keras.models.load_model(paths[0], compile=False)
    scaler = joblib.load(paths[1])
    pca = joblib.load(paths[2]) if len(paths) == 3 else None
    return model, scaler, pca


def predict(meta, features):
    files = [OUTPUT / "best_model.keras", OUTPUT / "scaler.pkl"]
    if meta["uses_pca"]:
        files.append(OUTPUT / "pca.pkl")
    model, scaler, pca = load_model(tuple((p, p.stat().st_mtime_ns) for p in files))
    if model.input_shape[1] != meta["n_features"]:
        raise ValueError("Dimensi model berbeda dari metadata evaluasi.")
    return hourly_scores(model, scaler, features, pca)


def header():
    road = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 150" preserveAspectRatio="xMaxYMax meet" aria-hidden="true">
        <circle cx="330" cy="65" r="37" fill="#ffc37e"/>
        <path fill="#29757b" d="M0 118L100 74 160 83 235 44 343 93 440 45V150H0Z"/>
        <path fill="#124555" d="M70 120V89H99V64H121V110H147V72H161V49H180V90H202V65H219V103H241V85H266V105H365V71H381V52H406V90H440V150H70Z"/>
        <path fill="#2b928c" d="M0 115Q138 80 285 106Q380 93 440 86V150H0Z"/>
        <path fill="#142f45" stroke="#99ded3" stroke-width="2"
          d="M37 154Q104 113 268 109Q338 104 288 93Q403 107 313 118Q234 129 220 154Z"/>
        <path fill="none" stroke="#ffe3ae" stroke-width="3" stroke-dasharray="15 12"
          d="M132 153Q170 122 289 114Q361 109 310 98"/>
      </svg>"""
    image = base64.b64encode(road.encode()).decode()
    st.html("""
    <style>
    .stMainBlockContainer {max-width:1300px; padding-top:3.8rem;}
    .st-key-controls, .st-key-result, .st-key-daily, .st-key-comparison {background:white;}
    .route {position:relative; overflow:hidden; border-radius:18px; padding:24px 30px;
            background:linear-gradient(110deg,#102b40,#125766); color:white;}
    .route::after {content:"";position:absolute;right:0;bottom:0;height:100%;width:40%;
                   background:url(data:image/svg+xml;base64,ROAD_IMAGE) no-repeat right bottom / contain;}
    .route small {font-size:12px; letter-spacing:2px; font-weight:700; color:#87e8d8;}
    .route h1 {margin:0; padding:6px 0; font-size:clamp(24px,3vw,36px); color:white;}
    .route p {margin:0; font-size:14px; color:#d8ebed;}
    @media(max-width:900px){.route::after{display:none}.route{padding:20px}}
    </style>
    <div class="route">
      <small>I-94 &nbsp; / &nbsp; ARAH BARAT</small>
      <h1>Simulasi kepadatan lalu lintas</h1>
      <p>Data historis Metro Interstate · 2012–2018</p>

    </div>
    """.replace("ROAD_IMAGE", image))


def daily_chart(scores, hour):
    data = pd.DataFrame({
        "Jam": [f"{h:02d}.00" for h in range(24)],
        "Skor": scores,
        "Kondisi": ["Padat" if s >= 0.5 else "Normal" for s in scores],
    })
    bars = alt.Chart(data).mark_bar(
        cornerRadiusTopLeft=4, cornerRadiusTopRight=4
    ).encode(
        x=alt.X("Jam:O", title=None, axis=alt.Axis(
            labelAngle=0, labelExpr="slice(datum.label,0,2)", labelOverlap=True
        )),
        y=alt.Y("Skor:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", tickCount=5)),
        color=alt.condition(alt.datum.Jam == f"{hour:02d}.00",
                            alt.value("#ed812e"), alt.value("#11847e")),
        tooltip=["Jam", "Kondisi", alt.Tooltip("Skor:Q", format=".1%")],
    )
    line = alt.Chart(pd.DataFrame({"limit": [0.5]})).mark_rule(
        color="#485c70", strokeDash=[5, 4]
    ).encode(y="limit:Q")
    st.altair_chart((bars + line).properties(height=200), width="stretch")


def simulate(meta):
    left, right = st.columns([2, 3], gap="medium")
    with left, st.container(border=True, key="controls"):
        st.subheader("Waktu dan cuaca")
        day = st.date_input(
            "Tanggal", date(2018, 9, 12), min_value=date(2012, 10, 2),
            max_value=date(2018, 9, 30), format="DD/MM/YYYY"
        )
        hour = st.slider("Jam setempat", 0, 23, 16, format="%02d.00")
        holiday = st.checkbox("Hari libur")
        a, b = st.columns(2)
        weather = a.selectbox("Cuaca", list(WEATHER), index=1)
        temp = b.number_input("Suhu (°C)", -29.7, 36.9, 18.0, step=0.5)
        clouds = st.slider("Tutupan awan (%)", 0, 100, 40)
        a, b = st.columns(2)
        rain = a.number_input("Hujan (mm/jam)", 0.0, 55.63, 0.0, step=0.1)
        snow = b.number_input("Salju (mm/jam)", 0.0, 0.51, 0.0, step=0.01)
    with right:
        if day is None:
            st.info("Pilih tanggal untuk menjalankan simulasi.")
            return
        inputs = hourly_features(day, holiday, weather, temp, clouds, rain, snow)
        scores = predict(meta, inputs)
        score = scores[hour]
        status = "Padat" if score >= 0.5 else "Normal"
        with st.container(border=True, key="result"):
            st.caption(f"{DAYS[day.weekday()]}, {day:%d/%m/%Y}  ·  Pukul {hour:02d}.00")
            a, b = st.columns(2)
            a.metric("Kondisi lalu lintas", status)
            b.metric("Skor kelas padat", f"{score:.1%}")
            st.progress(float(score))
            st.caption("Kelas padat berarti volume mencapai 5.000 kendaraan per jam atau lebih.")
        with st.container(border=True, key="daily"):
            st.subheader("Pola sepanjang hari")
            st.caption("Cuaca tetap sepanjang simulasi. Oranye menandai jam pilihan.")
            daily_chart(scores, hour)
            st.caption("Garis putus-putus menunjukkan ambang klasifikasi padat (50%).")
        st.caption(f"Model {meta['best_scenario_name']} · {meta['pipeline']}")


def evaluation(meta):
    path = OUTPUT / "perbandingan_semua_skenario.csv"
    frame = pd.read_csv(path)
    best = meta["best_scenario_id"]
    summary = meta["metrics_test"]
    a, b, c = st.columns(3)
    a.metric("Model terpilih", meta["best_scenario_name"], border=True)
    b.metric("Akurasi uji", f"{summary['accuracy']:.2%}", border=True)
    c.metric("F1 kelas padat", f"{summary['f1_score']:.2%}", border=True)
    with st.container(border=True, key="comparison"):
        st.subheader("Perbandingan enam skenario")
        st.write("Model dengan akurasi di atas 85% dinilai berdasarkan akurasi "
                 "(40%), F1 (35%), dan AUC (25%).")
        metric = st.selectbox("Metrik pembanding", METRICS, key="metric")
        chart = alt.Chart(frame).encode(
            y=alt.Y("Skenario:N", sort=None, title=None),
            x=alt.X(f"{metric}:Q", title=None, scale=alt.Scale(domain=[0, 1.12]),
                    axis=alt.Axis(format=".0%", values=[0, .25, .5, .75, 1])),
        )
        bars = chart.mark_bar(cornerRadiusEnd=4).encode(
            color=alt.condition(alt.datum.ID == best,
                                alt.value("#007970"), alt.value("#a6c4cd")),
            tooltip=["Pipeline", alt.Tooltip(f"{metric}:Q", format=".2%")],
        )
        labels = chart.mark_text(align="left", dx=6, color="#112f43").encode(
            text=alt.Text(f"{metric}:Q", format=".2%")
        )
        st.altair_chart((bars + labels).properties(height=210), width="stretch")
        st.caption(f"Warna hijau menandai model terpilih ({best}). "
                   "Presisi, recall, dan F1 mengukur kelas padat.")
        table = frame[["ID", "Pipeline", *METRICS]].rename(columns={"ID": "Skenario"})
        st.dataframe(table.style.format({m: "{:.2%}" for m in METRICS}), hide_index=True)
        st.download_button("Unduh evaluasi lengkap", path.read_bytes(), path.name, "text/csv")
        st.caption("Pembagian validasi dan perangkat berbeda antarskenario. "
                   "Waktu komputasi dalam CSV dipengaruhi perangkat masing-masing.")


def main():
    st.set_page_config(page_title="I-94 | Simulasi lalu lintas", layout="wide")
    header()
    try:
        meta = json.loads((OUTPUT / "best_model_metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st.error("Periksa best_model_metadata.json di evaluation/output/.")
        return

    tabs = st.tabs(["Simulasi", "Evaluasi model"])
    for tab, render in zip(tabs, [simulate, evaluation]):
        with tab:
            try:
                render(meta)
            except FileNotFoundError as error:
                st.error(f"Berkas evaluasi belum tersedia. Periksa {error.filename}.")
            except (ValueError, KeyError) as error:
                st.error(f"Periksa kecocokan hasil evaluasi. {error}")


if __name__ == "__main__":
    main()
