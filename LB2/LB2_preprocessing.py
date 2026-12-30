"""ЛБ № 2. Предварительная обработка Titanic."""
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).with_name("LB2_titanic.csv")
NUMERIC = ["age", "fare", "sibsp", "parch"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    print("ПЕРВИЧНЫЙ АНАЛИЗ")
    print(df.head().to_string(index=False))
    print("Размер:", df.shape)
    print("Типы данных:\n", df.dtypes)
    print("Пропуски до обработки:\n", df.isna().sum())
    print("Всего пропусков:", df.isna().sum().sum())
    return df


def fill_missing(df):
    print("\nОБРАБОТКА ПРОПУСКОВ")
    median = df["age"].median()
    mode = df["embarked"].mode()[0]
    df["age"] = df["age"].fillna(median)
    df["embarked"] = df["embarked"].fillna(mode)
    print("Медиана возраста:", median)
    print("Наиболее частый порт:", mode)
    print("Пропуски после обработки:\n", df.isna().sum())
    return df


def encode_categories(df):
    print("\nКОДИРОВАНИЕ")
    print(df[["sex", "embarked"]].head().to_string(index=False))
    df = pd.get_dummies(df, columns=["sex", "embarked"], dtype=int)
    print(df.head().to_string(index=False))
    print("Размер после кодирования:", df.shape)
    return df


def scale_features(df):
    print("\nМАСШТАБИРОВАНИЕ")
    print("До:\n", df[NUMERIC].head().to_string(index=False))
    df[NUMERIC] = StandardScaler().fit_transform(df[NUMERIC])
    print("После:\n", df[NUMERIC].head().to_string(index=False))
    print("Средние:\n", df[NUMERIC].mean().round(2))
    print("Стандартные отклонения:\n", df[NUMERIC].std(ddof=0).round(2))
    return df


def main():
    df = scale_features(encode_categories(fill_missing(load_data())))
    print("\nИТОГОВАЯ ПРОВЕРКА")
    print("Размер:", df.shape)
    print("Оставшиеся пропуски:", df.isna().sum().sum())
    print("Столбцы:", df.columns.tolist())
    print(df.head().to_string(index=False))
    print("Обработка данных завершена!")


if __name__ == "__main__":
    main()
