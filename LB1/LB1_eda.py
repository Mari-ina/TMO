"""ЛБ № 1. Запуск: python LB1_eda.py [--save-dir results]."""
import argparse
from pathlib import Path
import matplotlib
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris


def load_data():
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(columns={
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
    })
    df["target"] = df["target"].map({
        0: "setosa", 1: "versicolor", 2: "virginica"})
    return df


def describe_data(df):
    print("Первые пять строк:\n", df.head().to_string())
    print("\nРазмер датасета:", df.shape)
    df.info()
    print("\nСтатистика:\n", df.describe().round(4).to_string())
    print("\nПропуски:\n", df.isnull().sum().to_string())
    print("\nКоличество объектов каждого вида:\n",
          df["target"].value_counts().to_string())
    print("\nВиды ирисов:", df["target"].unique())


def plot_distributions(plt, df):
    fig1, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(data=df, x="target", color="#3274a1", ax=ax)
    ax.set(title="Количество объектов каждого вида Iris",
           xlabel="Вид ириса", ylabel="Количество объектов")
    axes = df.hist(figsize=(9, 6), bins=15)
    fig2 = axes.flat[0].figure
    fig2.suptitle("Распределение признаков Iris")
    fig2.tight_layout()
    fig3, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df.select_dtypes(include="number"), color="#3274a1", ax=ax)
    ax.set(title="Распределение числовых признаков Iris",
           xlabel="Признак", ylabel="Значение (см)")
    return fig1, fig2, fig3


def plot_species(plt, df):
    fig4, ax = plt.subplots(figsize=(8, 4.5))
    sns.scatterplot(data=df, x="petal_length", y="petal_width",
                    hue="target", s=80, ax=ax)
    ax.set(title="Зависимость длины лепестка от его ширины",
           xlabel="Длина лепестка (см)", ylabel="Ширина лепестка (см)")
    ax.legend(title="Вид ириса")
    fig5, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, feature in zip(axes.flat, df.select_dtypes(include="number")):
        sns.boxplot(data=df, x="target", y=feature, color="#3274a1", ax=ax)
        ax.set(title=feature, xlabel="Вид ириса", ylabel="Значение (см)")
    fig5.suptitle("Сравнение признаков между видами Iris")
    fig5.tight_layout()
    return fig4, fig5


def plot_correlation(plt, df):
    matrix = df.select_dtypes(include="number").corr()
    print("\nКорреляционная матрица:\n", matrix.round(6).to_string())
    fig6, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(matrix, annot=True, cmap="coolwarm", fmt=".2f",
                square=True, ax=ax)
    ax.set_title("Корреляция числовых признаков Iris")
    return fig6


def main():
    parser = argparse.ArgumentParser(description="Разведочный анализ Iris")
    parser.add_argument("--save-dir", type=Path)
    args = parser.parse_args()
    if args.save_dir:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = load_data()
    describe_data(df)
    figures = (*plot_distributions(plt, df), *plot_species(plt, df),
               plot_correlation(plt, df))
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        for i, fig in enumerate(figures, 1):
            fig.savefig(args.save_dir / f"lb1_{i}.png", dpi=170,
                        bbox_inches="tight")
            plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
