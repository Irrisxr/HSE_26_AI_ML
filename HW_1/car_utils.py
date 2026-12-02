
import re

import numpy as np
import pandas as pd


RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]


def parse_torque(value):
    """Возвращает момент в Н·м и верхнюю границу оборотов."""
    if pd.isna(value):
        return np.nan, np.nan

    text = str(value).lower().replace(",", "").strip()
    parts = re.split(r"@|\bat\b|/", text, maxsplit=1)
    torque_numbers = re.findall(r"\d+(?:\.\d+)?", parts[0])
    if not torque_numbers:
        return np.nan, np.nan

    torque = float(torque_numbers[0])
    if "kgm" in text and "nm" not in text:
        torque = torque * 9.80665

    rpm = np.nan
    if len(parts) > 1:
        rpm_numbers = re.findall(r"\d+(?:\.\d+)?", parts[1])
        if rpm_numbers:
            rpm = float(rpm_numbers[0])
            if len(rpm_numbers) > 1 and "+/-" in parts[1]:
                rpm = rpm + float(rpm_numbers[1])
            elif len(rpm_numbers) > 1 and ("-" in parts[1] or "~" in parts[1]):
                rpm = max(rpm, float(rpm_numbers[1]))

    return torque, rpm


def clean_numbers(data):
    """Убирает единицы измерения. Пропуски здесь не заполняются."""
    result = data.copy()
    for column in ["mileage", "engine", "max_power"]:
        numbers = result[column].astype("string").str.extract(r"(\d+(?:\.\d+)?)")[0]
        result[column] = pd.to_numeric(numbers, errors="coerce").astype(float)

    torque_data = result["torque"].apply(parse_torque).apply(pd.Series)
    torque_data.columns = ["torque", "max_torque_rpm"]
    result[["torque", "max_torque_rpm"]] = torque_data

    for column in ["year", "km_driven", "seats"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def prepare_features(data):
    """Готовит числовые признаки, марку, модель и признаки задания 24."""
    result = clean_numbers(data)
    result = result.drop(columns="selling_price", errors="ignore")
    names = result["name"].fillna("").astype(str).str.strip()
    result["name"] = names.str.split().str[0].str.lower()

    # seats остаётся числом: в обученном ColumnTransformer он уже отнесён к категориям.
    result["age"] = 2020 - result["year"]
    result["age_squared"] = result["age"] ** 2
    result["log_km"] = np.log1p(result["km_driven"].clip(lower=0))
    result["power_per_liter"] = result["max_power"] / (result["engine"].replace(0, np.nan) / 1000)
    result["power_squared"] = result["max_power"] ** 2
    result["model_name"] = names.str.split().str[:2].str.join(" ").str.lower().replace("", np.nan)
    for column in ["mileage", "engine", "max_power", "torque", "max_torque_rpm"]:
        result[column + "_missing"] = result[column].isna().astype(int)

    return result


def predict_prices(data, model):
    """Применяет сохранённую обработку и модель к новым строкам CSV."""
    missing = [column for column in RAW_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("В файле нет колонок: " + ", ".join(missing))
    if data.empty:
        raise ValueError("В файле нет строк с автомобилями.")
    features = prepare_features(data)
    return model.predict(features[model.feature_names_in_])
