# %% Зависимости и параметры
"""Запуск: python -m streamlit run LAB_TMO_WEB.py."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


DATA_PATH = Path(__file__).with_name("LB8_playstore.csv")
TREE = "Дерево решений"
FOREST = "Случайный лес"
COLORS = {TREE: "#365e98", FOREST: "#167669"}
SEED = 42


# %% Загрузка и очистка данных
@st.cache_data(show_spinner=False)
def load_data(path):
    raw = pd.read_csv(path)
    rating = pd.to_numeric(raw["Rating"], errors="coerce")
    valid = rating.between(1, 5)
    data = raw.loc[valid].assign(Rating=rating[valid])
    data = data.drop_duplicates(subset="App", keep="first").copy()

    size = data["Size"].str.extract(r"^(\d+(?:\.\d+)?)([kKmM])$")
    factor = size[1].str.lower().map({"k": 1 / 1024, "m": 1})
    data["Size_MB"] = pd.to_numeric(size[0], errors="coerce") * factor
    data["Reviews"] = pd.to_numeric(data["Reviews"], errors="coerce")
    data["Installs"] = pd.to_numeric(
        data["Installs"].str.replace(r"[,+]", "", regex=True), errors="coerce"
    )
    data["Price"] = pd.to_numeric(
        data["Price"].str.replace("$", "", regex=False), errors="coerce"
    )
    return data


# %% Предобработка, обучение и метрики
def fit_models(data, selected, settings):
    numeric = ["Reviews", "Size_MB", "Installs", "Price"]
    categorical = ["Category", "Type", "Content Rating"]
    x = data[numeric + categorical]
    x_train, x_test, y_train, y_test = train_test_split(
        x, data["Rating"], test_size=0.2, random_state=SEED
    )
    rows, predictions = [], {}
    for name in selected:
        prep = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median"), numeric),
            ("categories", Pipeline([
                ("fill", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical),
        ])
        model_class = (
            DecisionTreeRegressor if name == TREE
            else RandomForestRegressor
        )
        model = model_class(random_state=SEED, **settings[name])
        pipeline = Pipeline([("preprocess", prep), ("model", model)])
        pipeline.fit(x_train, y_train)
        pred = pipeline.predict(x_test)
        predictions[name] = pred
        rows.append({
            "Модель": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": root_mean_squared_error(y_test, pred),
            "R²": r2_score(y_test, pred),
        })
    return len(x_train), y_test, predictions, pd.DataFrame(rows)


# %% График фактических и прогнозных рейтингов
def rating_chart(actual, predictions):
    count = len(predictions)
    fig, axes = plt.subplots(
        1, count, figsize=(4.7 * count, 3.8), squeeze=False
    )
    for ax, (name, forecast) in zip(axes[0], predictions.items()):
        ax.plot([1, 5], [1, 5], ls="--", lw=1, color="#677485")
        ax.scatter(actual, forecast, s=13, alpha=0.23, color=COLORS[name])
        ax.set(
            title=name, xlabel="Фактический рейтинг",
            ylabel="Прогнозный рейтинг",
            xlim=(0.85, 5.15), ylim=(0.85, 5.15),
            xticks=range(1, 6), yticks=range(1, 6),
        )
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=1.25)
    return fig


# %% Макет приложения и загрузка набора данных
def main():
    st.set_page_config(page_title="Рейтинг приложений", layout="wide")
    st.html("""
        <style>
        .block-container {max-width: 1280px; padding-top: 2.9rem;}
        .lab-kicker {color: #217368; font-size: .9rem; font-weight: 650;
            letter-spacing: .07em; margin-bottom: .4rem;}
        h1 {letter-spacing: -.035em;}
        div[data-testid="stMetric"] {
            padding: .65rem .8rem; border-left: 3px solid #238172;
        }
        div[data-testid="stForm"] {border-radius: 14px; padding: 1.2rem;}
        </style>
        <p class="lab-kicker">GOOGLE PLAY STORE APPS</p>
    """)
    st.title("Рейтинг приложений")
    st.write("Обучите модели на одном наборе данных и сравните их прогнозы.")

    if not DATA_PATH.is_file():
        st.error("Поместите LB8_playstore.csv рядом с программой.")
        st.stop()
    data = load_data(DATA_PATH)

    # %% Форма выбора моделей и гиперпараметров
    controls, results = st.columns([1, 2.25], gap="large")
    with controls:
        with st.form("training"):
            st.subheader("Обучение")
            selected = st.multiselect(
                "Модели", [TREE, FOREST], default=[TREE, FOREST]
            )
            with st.expander("Гиперпараметры"):
                st.markdown("**Дерево решений**")
                tree_depth = st.slider("Глубина дерева", 1, 30, 8)
                tree_leaf = st.slider("Минимум объектов в листе", 1, 100, 30)
                st.markdown("**Случайный лес**")
                forest_depth = st.slider("Глубина деревьев леса", 1, 30, 10)
                forest_leaf = st.slider(
                    "Минимум объектов в листе леса", 1, 100, 5
                )
                trees = st.slider("Число деревьев", 10, 300, 120, step=10)
            submitted = st.form_submit_button(
                "Обучить модели", type="primary", width="stretch"
            )
        st.caption(f"Набор данных — {len(data):,} приложений".replace(",", " "))

    # %% Запуск обучения и вывод результатов
    with results:
        st.subheader("Результаты")
        if submitted and not selected:
            st.warning("Выберите хотя бы одну модель.")
        if submitted and selected:
            settings = {
                TREE: {"max_depth": tree_depth, "min_samples_leaf": tree_leaf},
                FOREST: {
                    "max_depth": forest_depth, "min_samples_leaf": forest_leaf,
                    "n_estimators": trees,
                },
            }
            with st.spinner("Идёт обучение моделей…"):
                st.session_state.last_run = fit_models(
                    data, selected, settings
                )
        if "last_run" not in st.session_state:
            st.info("Запустите обучение, чтобы увидеть метрики и графики.")
            return

        train_count, actual, predictions, table = st.session_state.last_run
        st.caption(
            f"Последний запуск · {train_count:,} в обучении · "
            f"{len(actual):,} в тесте".replace(",", " ")
        )
        best = table.loc[table["MAE"].idxmin()]
        st.markdown(f"**Лучшая MAE** · {best['Модель']}")
        for card, name in zip(st.columns(3), ["MAE", "RMSE", "R²"]):
            card.metric(name, f"{best[name]:.4f}".replace(".", ","))
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={
                name: st.column_config.NumberColumn(format="%.4f")
                for name in ("MAE", "RMSE", "R²")
            },
        )
        st.markdown("**Фактические и прогнозные рейтинги**")
        st.caption("Пунктир обозначает совпадение прогноза с фактом.")
        figure = rating_chart(actual, predictions)
        st.pyplot(figure, width="stretch")
        plt.close(figure)


# %% Точка входа
if __name__ == "__main__":
    main()
