# М9А «Конденсация газа»

Авторы — Кашков Сергей и Богославский Родион.

Методом Монте-Карло исследован двумерный решёточный газ при половинном
заполнении. Оценка температуры перехода — **T ≈ 0,56**.

## Установка и запуск

Требуется Python 3.11 или новее.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m gas_condensation
python -m unittest discover -s tests -v
```

Графики и данные сохраняются в `results/`. Параметры находятся
в [config.py](gas_condensation/config.py). Для анимации запустите
`python -m gas_condensation --live`. Пробел ставит её на паузу.

## Отчёт

В [PDF-отчёте](report/report.pdf) приведены формулы, графики и сравнение
с теорией. Для пересборки выполните:

```bash
python -m pip install -r requirements-report.txt
python -m report.build_report
```
