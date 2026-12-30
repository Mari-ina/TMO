"""ЛБ № 7. Прогноз временного ряда солнечной активности."""

from pathlib import Path
import argparse
import matplotlib

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.datasets import sunspots
from statsmodels.tsa.arima.model import ARIMA

TEST_SIZE = 30
LAGS = 5
OUT = Path(__file__).resolve().parent / "lab_results"


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
    }


def make_lags(series, n_lags):
    x, y = [], []
    for i in range(n_lags, len(series)):
        x.append(series[i - n_lags:i])
        y.append(series[i])
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def recursive_forecast(model, history, steps, n_lags):
    history = list(map(float, history))
    result = []
    for _ in range(steps):
        x = np.asarray(history[-n_lags:], dtype=float).reshape(1, -1)
        prediction = float(np.asarray(model.predict(x)).reshape(-1)[0])
        if not np.isfinite(prediction):
            raise ValueError("Модель вернула неконечное значение прогноза")
        result.append(prediction)
        history.append(prediction)
    return np.asarray(result)


def main():
    parser = argparse.ArgumentParser(description="Прогноз солнечной активности")
    parser.add_argument("--arima-only", action="store_true",
                        help="Проверить только ARIMA без gplearn и gmdh")
    parser.add_argument("--show", action="store_true", help="Показать графики")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = OUT / "arima_only" if args.arima_only else OUT / "full"
    out.mkdir(parents=True, exist_ok=True)
    if not args.arima_only:
        from gplearn.genetic import SymbolicRegressor
        import gmdh
    df = sunspots.load_pandas().data.copy()
    years = df["YEAR"].to_numpy(dtype=int)
    values = df["SUNACTIVITY"].to_numpy(dtype=float)

    train = values[:-TEST_SIZE]
    test = values[-TEST_SIZE:]
    test_years = years[-TEST_SIZE:]
    print(f"Данные: {len(values)} наблюдений, {years[0]}–{years[-1]}")
    print(f"Обучение: {years[0]}–{years[-TEST_SIZE-1]} ({len(train)})")
    print(f"Тест: {test_years[0]}–{test_years[-1]} ({len(test)})")

    plt.figure(figsize=(12, 5))
    plt.plot(years, values, color="navy", linewidth=1)
    plt.axvline(test_years[0], color="darkred", linestyle="--", label="Начало теста")
    plt.title("Годовая солнечная активность, 1700–2008")
    plt.xlabel("Год")
    plt.ylabel("Число солнечных пятен")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "01_full_series.png", dpi=180)
    if args.show:
        plt.show()
    plt.close()

    print("\n1/4: ARIMA(5,0,0)", flush=True)
    arima = ARIMA(train, order=(5, 0, 0)).fit()
    pred_arima = np.asarray(arima.forecast(steps=TEST_SIZE), dtype=float)

    forecasts = {"ARIMA": pred_arima}
    if not args.arima_only:
        print("2/4: Символьная регрессия (gplearn)", flush=True)
        symbolic = SymbolicRegressor(
            population_size=500,
            generations=15,
            tournament_size=20,
            stopping_criteria=0.01,
            const_range=(-10, 10),
            init_depth=(2, 4),
            function_set=("add", "sub", "mul", "div"),
            metric="mse",
            parsimony_coefficient=0.001,
            random_state=42,
            verbose=0,
        )
        symbolic.fit(np.arange(len(train)).reshape(-1, 1), train)
        pred_symbolic = symbolic.predict(
            np.arange(len(train), len(values)).reshape(-1, 1)
        )
        print("Формула символьной регрессии:", symbolic._program)

        x_train, y_train = make_lags(train, LAGS)
        print("Матрица признаков GMDH:", x_train.shape)

        print("3/4: COMBI из библиотеки gmdh", flush=True)
        combi = gmdh.Combi()
        combi.fit(x_train, y_train)
        pred_combi = recursive_forecast(combi, train, TEST_SIZE, LAGS)

        print("4/4: MIA из библиотеки gmdh", flush=True)
        mia = gmdh.Mia()
        mia.fit(x_train, y_train)
        pred_mia = recursive_forecast(mia, train, TEST_SIZE, LAGS)

        forecasts = {
            "ARIMA": pred_arima,
            "Символьная регрессия": pred_symbolic,
            "COMBI (gmdh)": pred_combi,
            "MIA (gmdh)": pred_mia,
        }
    rows = []
    for name, prediction in forecasts.items():
        rows.append({"Метод": name, **metrics(test, prediction)})
    results = pd.DataFrame(rows)
    print("\n=== ИТОГОВОЕ СРАВНЕНИЕ ===")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    forecast_table = pd.DataFrame({
        "Год": test_years,
        "Фактическое значение": test,
        **forecasts,
    })
    results.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    forecast_table.to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(12, 6))
    plt.plot(test_years, test, color="black", linewidth=2.5, label="Фактические значения")
    for name, prediction in forecasts.items():
        plt.plot(test_years, prediction, linewidth=1.7, label=name)
    plt.title("Прогноз солнечной активности: сравнение методов")
    plt.xlabel("Год")
    plt.ylabel("Число солнечных пятен")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "02_forecasts.png", dpi=180)
    if args.show:
        plt.show()
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results))
    width = 0.35
    ax.bar(x - width / 2, results["MAE"], width, label="MAE")
    ax.bar(x + width / 2, results["RMSE"], width, label="RMSE")
    ax.set_xticks(x, results["Метод"], rotation=12)
    ax.set_ylabel("Ошибка")
    ax.set_title("Сравнение качества прогнозирования")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "03_metrics.png", dpi=180)
    if args.show:
        plt.show()
    plt.close(fig)

    print("\nГотово. Файлы сохранены в:", out)
    print("01_full_series.png, 02_forecasts.png, 03_metrics.png")
    print("metrics.csv, predictions.csv")


if __name__ == "__main__":
    main()
