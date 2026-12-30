"""ЛР № 3. Классификация Iris и подбор параметра K."""
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV,
    KFold, StratifiedKFold,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

SEED = 42
PARAM_GRID = {"knn__n_neighbors": list(range(1, 26, 2))}


def make_model(k=5):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k)),
    ])


def load_and_split():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    print("1. ЗАГРУЗКА ДАТАСЕТА IRIS")
    print("Размер датасета:", X.shape)
    print("Количество классов:", len(iris.target_names))
    print("Названия классов:", iris.target_names)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y,
    )
    print("\n2. РАЗДЕЛЕНИЕ ВЫБОРКИ")
    print("Размер обучающей выборки:", X_train.shape)
    print("Размер тестовой выборки:", X_test.shape)
    return X_train, X_test, y_train, y_test, iris.target_names


def baseline(X_train, X_test, y_train, y_test, names):
    model = make_model(5).fit(X_train, y_train)
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    print("\n3. ИСХОДНАЯ МОДЕЛЬ KNN")
    print("K = 5")
    print("Accuracy:", round(accuracy, 4))
    print("\nОтчёт классификации:")
    print(classification_report(y_test, pred, target_names=names))
    return accuracy


def search_models(X_train, X_test, y_train, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    grid = GridSearchCV(make_model(), PARAM_GRID, cv=cv,
                        scoring="accuracy", n_jobs=1)
    random = RandomizedSearchCV(
        make_model(), PARAM_GRID, n_iter=10, cv=cv,
        scoring="accuracy", random_state=SEED, n_jobs=1,
    )
    rows = []
    for number, name, search in [(4, "GridSearchCV", grid),
                                 (5, "RandomizedSearchCV", random)]:
        search.fit(X_train, y_train)
        k = search.best_params_["knn__n_neighbors"]
        acc = accuracy_score(y_test, search.predict(X_test))
        print(f"\n{number}. РЕЗУЛЬТАТЫ {name.upper()}")
        print("Лучшие параметры:", search.best_params_)
        print("Лучшая средняя Accuracy на CV:", round(search.best_score_, 4))
        print("Accuracy на тестовой выборке:", round(acc, 4))
        rows.append((name, k, acc))
    return rows


def compare_cv(X_train, y_train):
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    grid = GridSearchCV(make_model(), PARAM_GRID, cv=cv,
                        scoring="accuracy", n_jobs=1)
    grid.fit(X_train, y_train)
    print("\n6. РЕЗУЛЬТАТЫ KFOLD")
    print("Лучшие параметры:", grid.best_params_)
    print("Лучшая средняя Accuracy на CV:", round(grid.best_score_, 4))


def main():
    X_train, X_test, y_train, y_test, names = load_and_split()
    acc = baseline(X_train, X_test, y_train, y_test, names)
    rows = search_models(X_train, X_test, y_train, y_test)
    compare_cv(X_train, y_train)
    results = pd.DataFrame(
        [("Исходная KNN", 5, acc)] + rows,
        columns=["Модель", "K", "Accuracy на тесте"],
    )
    print("\n7. СРАВНЕНИЕ МОДЕЛЕЙ")
    print(results.to_string(index=False))
    print("\nОбучение и оценка моделей завершены!")


if __name__ == "__main__":
    main()
