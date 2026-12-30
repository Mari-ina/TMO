"""ЛР № 5. Ансамблевые методы классификации Iris."""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier, RandomForestClassifier,
    AdaBoostClassifier, GradientBoostingClassifier,
)
from sklearn.metrics import accuracy_score


def load_and_split():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    print("1. ЗАГРУЗКА ДАТАСЕТА IRIS")
    print("Размер датасета:", X.shape)
    print("Количество классов:", len(iris.target_names))
    print("Названия классов:", iris.target_names)
    print("Количество пропусков:", X.isna().sum().sum())
    split = train_test_split(X, y, test_size=0.2,
                             random_state=42, stratify=y)
    print("\n2. РАЗДЕЛЕНИЕ ВЫБОРКИ")
    print("Обучающая выборка:", split[0].shape)
    print("Тестовая выборка:", split[1].shape)
    return split


def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=42),
            n_estimators=100, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, random_state=42),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({"Модель": name,
                     "Accuracy": accuracy_score(y_test, pred)})
    table = pd.DataFrame(rows).sort_values(
        "Accuracy", ascending=False, kind="stable").reset_index(drop=True)
    print("\n3. СРАВНЕНИЕ КАЧЕСТВА АНСАМБЛЕЙ")
    print(table.round(4).to_string(index=False))
    best = table.loc[table["Accuracy"] == table["Accuracy"].max()]
    print("Лучшие модели:", ", ".join(best["Модель"]))
    print("Лучшая Accuracy:", round(table["Accuracy"].max(), 4))
    return table


def comparison_chart(plt, table):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bars = ax.bar(table["Модель"], table["Accuracy"], color="#365e98")
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set(title="Сравнение качества ансамблевых моделей",
           xlabel="Модель", ylabel="Accuracy", ylim=(0, 1.08))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Ансамбли Iris")
    parser.add_argument("--save-dir", type=Path, help="Папка для PNG")
    args = parser.parse_args()
    if args.save_dir:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = train_models(*load_and_split())
    fig = comparison_chart(plt, table)
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save_dir / "lb5_model_comparison.png", dpi=200)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
