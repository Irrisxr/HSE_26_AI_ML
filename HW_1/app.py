import base64
import json
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import r2_score, root_mean_squared_error
import streamlit as st

from car_utils import RAW_COLUMNS, clean_numbers, predict_prices


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "best_pipeline.pickle"
NOTEBOOK_PATH = ROOT / "AI_HW1_Regression_with_inference_pro.ipynb"
st.set_page_config(page_title="Цена автомобиля", page_icon="🚗", layout="wide")


@st.cache_resource
def load_model(model_modified):
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
    return model


@st.cache_data
def load_results(model_modified, train_modified, test_modified):
    model = load_model(model_modified)
    raw_train = pd.read_csv(ROOT / "data/cars_train.csv")
    raw_test = pd.read_csv(ROOT / "data/cars_test.csv")
    train_unique = raw_train.drop_duplicates(
        subset=raw_train.columns.drop("selling_price")
    ).reset_index(drop=True)

    train = clean_numbers(train_unique)
    numeric_columns = train.select_dtypes("number").columns.drop("selling_price")
    train[numeric_columns] = train[numeric_columns].fillna(train[numeric_columns].median())
    train["engine"] = train["engine"].astype(int)
    train["seats"] = train["seats"].astype(int)

    test_prediction = predict_prices(raw_test, model)
    y_test = raw_test["selling_price"].to_numpy()
    relative_error = (test_prediction - y_test) / y_test
    weights = np.where(relative_error < 0, 2.0, 1.0)
    summary = {
        "test_r2": r2_score(y_test, test_prediction),
        "test_rmse": root_mean_squared_error(y_test, test_prediction),
        "test_business": np.mean(np.abs(relative_error) <= 0.1),
        "test_asymmetric": np.mean(weights * relative_error ** 2),
    }

    pipeline = model.regressor_
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pd.DataFrame({
        "feature": names,
        "coefficient": pipeline.named_steps["model"].coef_,
    })
    coefficients["abs_coefficient"] = coefficients["coefficient"].abs()
    coefficients = coefficients.sort_values("abs_coefficient", ascending=False)

    return raw_train, train, summary, coefficients


@st.cache_data
def load_notebook_plots(notebook_modified):
    if not NOTEBOOK_PATH.exists():
        return {}
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    plots = {}
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        name = None
        if "sns.pairplot(df_train[" in source:
            name = "Попарные графики: train"
        elif "sns.pairplot(df_test[" in source:
            name = "Попарные графики: test"
        elif "sns.heatmap(df_train[" in source:
            name = "Пирсон"
        elif "sns.heatmap(library_spearman," in source:
            name = "Спирмен"
        elif "sns.heatmap(phik_matrix," in source:
            name = "Phi-k"
        elif 'sns.histplot(df_train["selling_price"]' in source:
            name = "Цена и логарифм цены"
        if name:
            for output in cell.get("outputs", []):
                encoded = output.get("data", {}).get("image/png")
                if encoded:
                    plots[name] = base64.b64decode(encoded)
    return plots


required_files = [MODEL_PATH, ROOT / "data/cars_train.csv", ROOT / "data/cars_test.csv"]
missing_files = [path.name for path in required_files if not path.exists()]
if missing_files:
    st.error("Не найдены файлы: " + ", ".join(missing_files))
    st.stop()

model_modified = MODEL_PATH.stat().st_mtime_ns
model = load_model(model_modified)
raw_train, train, summary, coefficients = load_results(
    model_modified,
    (ROOT / "data/cars_train.csv").stat().st_mtime_ns,
    (ROOT / "data/cars_test.csv").stat().st_mtime_ns,
)
notebook_modified = NOTEBOOK_PATH.stat().st_mtime_ns if NOTEBOOK_PATH.exists() else 0
plots = load_notebook_plots(notebook_modified)

st.title("Цена подержанного автомобиля")
st.caption("Данные индийского рынка до 2020 года. Цены указаны в индийских рупиях (INR).")
cards = st.columns(4)
cards[0].metric("R² на test", f"{summary['test_r2']:.3f}")
cards[1].metric("RMSE на test, INR", f"{summary['test_rmse']:,.0f}")
cards[2].metric("Ошибка не больше 10%", f"{summary['test_business']:.1%}")
cards[3].metric("Штраф за ошибки", f"{summary['test_asymmetric']:.3f}")

prediction_tab, data_tab, results_tab, weights_tab = st.tabs([
    "Прогноз", "Графики", "Результаты моделей", "Коэффициенты",
])

with prediction_tab:
    mode = st.radio("Способ ввода", ["Заполнить форму", "Загрузить CSV"], horizontal=True, label_visibility="collapsed")
    if mode == "Заполнить форму":
        with st.form("car_form"):
            first, second, third = st.columns(3)
            with first:
                name = st.text_input("Марка и модель", value="Maruti Swift")
                year = st.number_input("Год выпуска", min_value=1983, max_value=2020, value=2016)
                km_driven = st.number_input("Пробег, км", min_value=0, max_value=3000000, value=60000, step=1000)
                owner = st.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
            with second:
                fuel = st.selectbox("Топливо", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
                seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
                transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
                seats = st.number_input("Число мест", min_value=2, max_value=14, value=5)
            with third:
                mileage = st.number_input("Экономичность: км/л, для CNG/LPG — км/кг", min_value=0.0, max_value=100.0, value=20.0)
                engine = st.number_input("Объём двигателя, см³", min_value=100, max_value=10000, value=1197)
                max_power = st.number_input("Мощность, bhp", min_value=1.0, max_value=1000.0, value=82.0)
                torque = st.number_input("Крутящий момент, Н·м", min_value=1.0, max_value=2000.0, value=113.0)
                torque_rpm = st.number_input("Верхняя граница оборотов момента, об/мин", min_value=100, max_value=10000, value=4200)
            submitted = st.form_submit_button("Рассчитать цену")
        if submitted:
            if not name.strip():
                st.error("Введите марку и модель автомобиля.")
            else:
                unit = "km/kg" if fuel in ["CNG", "LPG"] else "kmpl"
                car = pd.DataFrame([{
                    "name": name, "year": year, "km_driven": km_driven,
                    "fuel": fuel, "seller_type": seller_type, "transmission": transmission,
                    "owner": owner, "mileage": f"{mileage} {unit}", "engine": f"{engine} CC",
                    "max_power": f"{max_power} bhp", "torque": f"{torque}Nm@ {torque_rpm}rpm",
                    "seats": seats,
                }])
                price = predict_prices(car, model)[0]
                st.success(f"Прогноз цены: {price:,.0f} INR")
    else:
        st.write("Загрузите CSV с колонками из примера. Реальную цену указывать не нужно.")
        example = pd.read_csv(ROOT / "data/cars_test.csv")[RAW_COLUMNS].head(5)
        st.download_button("Скачать пример CSV", example.to_csv(index=False).encode("utf-8-sig"), "example_cars.csv", "text/csv")
        uploaded = st.file_uploader("Файл с автомобилями", type="csv")
        if uploaded is not None:
            try:
                cars = pd.read_csv(uploaded)
                result = cars.copy()
                result["predicted_price_INR"] = predict_prices(cars, model)
                st.dataframe(result, hide_index=True)
                st.download_button("Скачать прогнозы", result.to_csv(index=False).encode("utf-8-sig"), "predictions.csv", "text/csv")
            except (ValueError, UnicodeError, pd.errors.ParserError) as error:
                st.error("Не удалось обработать файл: " + str(error))

with data_tab:
    st.write(f"Исходный train: {len(raw_train)} строк. После удаления повторов: {len(train)}.")
    graph_options = ["Цена и логарифм цены", "Пирсон", "Спирмен", "Phi-k", "Попарные графики: train", "Попарные графики: test"]
    graph = st.selectbox("График из ноутбука", graph_options)
    if graph in plots:
        st.image(plots[graph])
    else:
        st.info("Этот график появится после выполнения и сохранения ячеек ноутбука.")
    st.subheader("Связь признака с ценой")
    feature = st.selectbox("Признак", ["year", "km_driven", "mileage", "engine", "max_power", "torque", "seats", "max_torque_rpm"])
    fig = plt.figure(figsize=(10, 4))
    sns.scatterplot(data=train, x=feature, y="selling_price", alpha=0.25, s=12)
    plt.xlabel(feature)
    plt.ylabel("Цена, INR")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with results_tab:
    st.subheader("Сравнение моделей")
    comparison = pd.read_csv(ROOT / "artifacts/model_comparison.csv")
    metrics = comparison[["model", "train_R2", "test_R2", "train_MSE", "test_MSE"]]
    st.dataframe(metrics.round(3), hide_index=True, height="content")
    st.download_button("Скачать метрики", metrics.to_csv(index=False).encode("utf-8-sig"), "model_metrics.csv", "text/csv")
    cv_results = pd.read_csv(ROOT / "artifacts/cv_results.csv")
    st.write("Подбор параметров по R² на 10 фолдах:")
    st.dataframe(cv_results.sort_values("CV_R2", ascending=False).round(3), hide_index=True)

with weights_tab:
    st.subheader("Коэффициенты сохранённой модели")
    st.write("Модель с логарифмом цены")
    count = st.slider("Сколько коэффициентов показать", min_value=1, max_value=min(50, len(coefficients)), value=min(15, len(coefficients)))
    selected = coefficients.head(count).sort_values("coefficient").copy()
    selected["feature"] = selected["feature"].str.replace("numeric__", "", regex=False).str.replace("category__", "", regex=False)
    fig = plt.figure(figsize=(10, max(4, count * 0.3)))
    colors = ["#dc6b55" if value < 0 else "#3486b8" for value in selected["coefficient"]]
    plt.barh(selected["feature"], selected["coefficient"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Коэффициент в log(1 + цена)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
