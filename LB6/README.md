# ЛР № 6. Стекинг и многослойный персептрон

Классификация Iris: StackingClassifier и MLPClassifier. Датасет встроен в scikit-learn; скачивание CSV не требуется.

## Запуск (Python 3.11–3.12)

```bash
python -m pip install -r requirements.txt
python LB6_stacking_mlp.py
```

Сохранение графика без открытия окна:

```bash
python LB6_stacking_mlp.py --save-dir results
```

## Результаты проверенного запуска

| Модель | Accuracy |
|---|---:|
| MLP | 0.9667 |
| Stacking | 0.9333 |

Разбиение 80/20, random_state=42, stratify=y. Версии библиотек указаны в requirements.txt. Отчёт — LB6_report.pdf.
