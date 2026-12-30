# ЛР № 5. Ансамблевые методы машинного обучения

Классификация Iris четырьмя алгоритмами: Bagging, Random Forest, AdaBoost и Gradient Boosting. Разбиение 80/20, random_state=42, стратификация. Оценка по Accuracy.

## Запуск (Python 3.11–3.12)

```bash
python -m pip install -r requirements.txt
python LB5_ensemble.py
```

Сохранение графика без открытия окна:

```bash
python LB5_ensemble.py --save-dir results
```

Iris загружается из scikit-learn; отдельный CSV не нужен.

## Результаты проверенного запуска

| Модель | Accuracy |
|---|---:|
| Bagging | 0.9667 |
| Gradient Boosting | 0.9667 |
| AdaBoost | 0.9333 |
| Random Forest | 0.9000 |

Отчёт: `LB5_report.pdf`. Код восстановлен по исходному отчёту; добавлен режим сохранения графика и вывод всех моделей с максимальной точностью.
