"""Uji fitur historis dan interaksi aplikasi tanpa browser."""

import json
import unittest
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app.traffic import WEATHER, hourly_features

ROOT = Path(__file__).resolve().parents[1]


class TrafficTest(unittest.TestCase):
    def test_feature_order_and_scaling(self):
        meta = json.loads((ROOT / "scenario-3/output/metadata.json").read_text())
        scaler = joblib.load(ROOT / "evaluation/output/scaler.pkl")
        example = pd.read_csv(
            ROOT / "scenario-1/output/4.1_contoh_sebelum_sesudah_scaler.csv"
        ).iloc[0]
        for weather, category in WEATHER.items():
            features = hourly_features(
                date(2018, 9, 16), False, weather, example.temp - 273.15,
                example.clouds_all, example.rain_1h, 0.0
            )
            self.assertEqual(list(features), meta["feature_names"])
            flags = features.filter(like="weather_main_")
            self.assertTrue((flags.sum(axis=1) == int(category != "Clear")).all())
            if category != "Clear":
                self.assertTrue((flags[f"weather_main_{category}"] == 1).all())
            scaled = scaler.transform(features.to_numpy())[int(example.hour)]
            for key in ("temp", "rain_1h", "clouds_all", "hour", "dayofweek"):
                self.assertAlmostEqual(scaled[features.columns.get_loc(key)],
                                       example[f"{key}_scaled"], places=5)

    def test_simulation(self):
        app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.metric[0].value, "Padat")
        scores = app.dataframe[0].value
        self.assertEqual(len(scores), 6)
        self.assertEqual(scores.loc[scores.Akurasi.idxmax(), "Skenario"], "S1")
        app.slider[0].set_value(2).run()
        self.assertEqual(app.metric[0].value, "Normal")
        app.selectbox[0].select("Hujan")
        app.number_input[1].set_value(2.0)
        app.checkbox[0].check().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(np.isfinite(float(app.metric[1].value.strip("%"))))

    def test_evaluation(self):
        output = ROOT / "evaluation/output"
        meta = json.loads((output / "best_model_metadata.json").read_text())
        app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=60).run()
        self.assertEqual(app.metric[2].value, meta["best_scenario_name"])
        frame = pd.read_csv(output / "perbandingan_semua_skenario.csv")
        self.assertEqual(app.dataframe[0].value.Skenario.tolist(), frame.ID.tolist())
        for metric in ("Recall", "F1-Score", "AUC", "Presisi"):
            app.selectbox(key="metric").select(metric).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
