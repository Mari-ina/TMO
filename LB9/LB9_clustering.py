# %% Зависимости и параметры
"""ЛБ № 9. Для запуска: python LB9_clustering.py [--save-dir папка]."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).with_name("LB9_iris.csv")
SEED = 42
K = 3
MIN_SAMPLES = 5
EPS_QUANTILE = 0.85


# %% Исходные данные и стандартизация
def prepare_data(path):
    features = pd.read_csv(path)
    if features.shape[1] < 3 or features.isna().any().any():
        raise ValueError("Нужны как минимум три признака без пропусков.")
    if len(features.select_dtypes(include="number").columns) != features.shape[1]:
        raise ValueError("Все признаки в CSV должны быть числовыми.")
    d1 = StandardScaler().fit_transform(features)
    print("D1:", d1.shape, "| всего пропусков:", features.isna().sum().sum())
    print(features.head(3).to_string(index=False))
    print("Средние после стандартизации:", np.round(d1.mean(axis=0), 6))
    print("Стандартные отклонения:", np.round(d1.std(axis=0), 6))
    return d1


# %% Два способа снижения размерности
def reduce_dimensions(d1):
    pca = PCA(n_components=2, svd_solver="full")
    d2 = pca.fit_transform(d1)
    d3 = TSNE(
        n_components=2, perplexity=30, init=d2 * 1e-4,
        learning_rate="auto", random_state=SEED,
    ).fit_transform(d1)
    ratios = 100 * pca.explained_variance_ratio_
    print("D2:", d2.shape, "| D3:", d3.shape)
    print("Вклад компонент PCA, %:", ratios.round(2))
    print(f"Суммарный вклад PCA: {ratios.sum():.2f}%")
    return {"D1": d1, "D2": d2, "D3": d3}


# %% Исследование числа кластеров
def compare_k(d1):
    rows = []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(d1)
        rows.append((k, model.inertia_, silhouette_score(d1, model.labels_)))
    table = pd.DataFrame(rows, columns=["k", "Инерция", "Силуэт"])
    print(table.round(4).to_string(index=False))


# %% Настройка DBSCAN и оценка результатов
def dbscan_labels(values):
    neighbors = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(values)
    distances = neighbors.kneighbors(values, return_distance=True)[0]
    # При явной передаче values первая соседняя точка — сам объект.
    eps = float(np.quantile(distances[:, -1], EPS_QUANTILE))
    labels = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(values)
    return eps, labels


def evaluate(values, labels):
    mask = labels != -1
    x_valid, y_valid = values[mask], labels[mask]
    count = len(np.unique(y_valid))
    scores = [np.nan, np.nan, np.nan]
    if 2 <= count < len(y_valid):
        scores = [
            silhouette_score(x_valid, y_valid),
            davies_bouldin_score(x_valid, y_valid),
            calinski_harabasz_score(x_valid, y_valid),
        ]
    return count, int((~mask).sum()), *scores


# %% Кластеризация D1, D2 и D3
def cluster_all(datasets):
    rows, assignments = [], {}
    for name, values in datasets.items():
        eps, labels_db = dbscan_labels(values)
        assignments[name] = {
            "K-Means": KMeans(
                n_clusters=K, n_init=20, random_state=SEED,
            ).fit_predict(values),
            "Уорд": AgglomerativeClustering(
                n_clusters=K, linkage="ward",
            ).fit_predict(values),
            "DBSCAN": labels_db,
        }
        print(f"{name}: eps DBSCAN = {eps:.4f}")
        for method, labels in assignments[name].items():
            scores = evaluate(values, labels)
            rows.append((name, method, *scores))
            ids, sizes = np.unique(labels, return_counts=True)
            counts = dict(zip(ids.tolist(), sizes.tolist()))
            print(f"  {method}: размеры групп {counts}")
    table = pd.DataFrame(rows, columns=[
        "Набор", "Метод", "Кластеры", "Шум", "Silhouette", "DB", "CH",
    ])
    print(table.round(4).to_string(index=False))
    return assignments


# %% PCA и t-SNE без раскраски по кластерам
def plot_reductions(plt, datasets):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.45), layout="constrained")
    for ax, name, method in zip(axes, ("D2", "D3"), ("PCA", "t-SNE")):
        x = datasets[name]
        ax.scatter(x[:, 0], x[:, 1], s=21, color="#24518a", alpha=.75)
        ax.set(title=f"{name}: {method}", xlabel="Ось 1", ylabel="Ось 2")
        ax.grid(alpha=.18)
    return fig


# %% Результаты девяти разбиений
def plot_clusters(plt, datasets, assignments):
    fig, axes = plt.subplots(3, 3, figsize=(9, 7.2), layout="constrained")
    colors = ("#24518a", "#258271", "#bf7035", "#8756a0")
    for row, (name, methods) in enumerate(assignments.items()):
        # Метки D1 вычислены в четырёх измерениях; для показа берём PCA.
        xy = datasets["D2"] if name == "D1" else datasets[name]
        for ax, (method, labels) in zip(axes[row], methods.items()):
            for group in np.unique(labels):
                x = xy[labels == group]
                color = "#777777" if group == -1 else colors[group % len(colors)]
                marker = "x" if group == -1 else "o"
                ax.scatter(x[:, 0], x[:, 1], color=color, marker=marker,
                           s=14, alpha=.8)
            ax.set_title(f"{name} · {method}", fontsize=10)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=.13)
    return fig


# %% Запуск и вывод графиков
def main():
    parser = argparse.ArgumentParser(description="Кластеризация Iris")
    parser.add_argument("--save-dir", type=Path, help="Папка для двух PNG")
    args = parser.parse_args()
    if args.save_dir:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d1 = prepare_data(DATA_PATH)
    datasets = reduce_dimensions(d1)
    compare_k(d1)
    assignments = cluster_all(datasets)
    figures = {
        "lb9_reductions.png": plot_reductions(plt, datasets),
        "lb9_clusters.png": plot_clusters(plt, datasets, assignments),
    }
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            figure.savefig(args.save_dir / name, dpi=170)
            plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
