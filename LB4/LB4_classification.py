"""ЛР № 4. Сравнение классификаторов Iris."""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, f1_score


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
    return iris, split


def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Логистическая регрессия": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf")),
        ]),
        "Дерево решений": DecisionTreeClassifier(
            max_depth=4, random_state=42),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({"Модель": name,
                     "Accuracy": accuracy_score(y_test, pred),
                     "F1-score": f1_score(y_test, pred, average="weighted")})
    print("\n3. СРАВНЕНИЕ КАЧЕСТВА МОДЕЛЕЙ")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    return models["Дерево решений"]


def feature_chart(plt, tree, features):
    importance = pd.DataFrame({
        "Признак": features,
        "Важность": tree.feature_importances_,
    }).sort_values("Важность", ascending=False)
    print("\n4. ВАЖНОСТЬ ПРИЗНАКОВ")
    print(importance.to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.barh(importance["Признак"], importance["Важность"], color="#365e98")
    ax.set(xlabel="Важность признака", ylabel="Признак",
           title="Важность признаков в дереве решений")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    return fig


def tree_chart(plt, tree, features, classes):
    fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")
    plot_tree(tree, feature_names=list(features), class_names=list(classes),
              filled=True, rounded=True, fontsize=9, ax=ax)
    ax.set_title("Дерево решений для классификации ирисов")
    print("\n5. ПРАВИЛА ДЕРЕВА РЕШЕНИЙ")
    print(export_text(tree, feature_names=list(features)))
    return fig


def main():
    parser = argparse.ArgumentParser(description="Классификация Iris")
    parser.add_argument("--save-dir", type=Path, help="Папка для двух PNG")
    args = parser.parse_args()
    if args.save_dir:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iris, split = load_and_split()
    tree = train_models(*split)
    figures = {
        "lb4_feature_importance.png": feature_chart(plt, tree, iris.feature_names),
        "lb4_decision_tree.png": tree_chart(plt, tree, iris.feature_names,
                                            iris.target_names),
    }
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in figures.items():
            fig.savefig(args.save_dir / name, dpi=200)
            plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
