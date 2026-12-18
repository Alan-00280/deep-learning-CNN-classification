"""Masukan CNN untuk 24 jam dengan cuaca yang tetap."""

import numpy as np
import pandas as pd

# Clear adalah kategori acuan yang dihapus oleh get_dummies(drop_first=True).
WEATHER = {
    "Cerah": "Clear",
    "Berawan": "Clouds",
    "Gerimis": "Drizzle",
    "Kabut tebal": "Fog",
    "Kabut kering": "Haze",
    "Kabut tipis": "Mist",
    "Hujan": "Rain",
    "Asap": "Smoke",
    "Salju": "Snow",
    "Angin kencang": "Squall",
    "Badai petir": "Thunderstorm",
}


def hourly_features(day, holiday, weather, temperature, clouds, rain, snow):
    hours = np.arange(24)
    weekday = day.weekday()
    features = pd.DataFrame({
        "temp": temperature + 273.15,
        "rain_1h": rain,
        "snow_1h": snow,
        "clouds_all": clouds,
        "is_holiday": int(holiday),
        "hour": hours,
        "dayofweek": weekday,
        "month": day.month,
        "year": day.year,
        "is_weekend": int(weekday >= 5),
    })
    for name, value, period in [
        ("hour", hours, 24), ("dow", weekday, 7), ("month", day.month, 12)
    ]:
        angle = 2 * np.pi * value / period
        features[f"{name}_sin"] = np.sin(angle)
        features[f"{name}_cos"] = np.cos(angle)

    for category in sorted(set(WEATHER.values()) - {"Clear"}):
        features[f"weather_main_{category}"] = float(WEATHER[weather] == category)
    return features


def hourly_scores(model, scaler, features, pca=None):
    scaled = scaler.transform(features.to_numpy())
    if pca is not None:
        scaled = pca.transform(scaled)
    return model(scaled[..., None], training=False).numpy().ravel()
