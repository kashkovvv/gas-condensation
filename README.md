# М9А «Конденсация газа»

Авторы — Кашков Сергей и Богославский Родион.

Конденсация газа на квадратной и кубической решётках при половинном заполнении.
Методом Монте-Карло получили оценки температуры перехода **0,56 для 2D**
и **1,12 для 3D** в единицах модели.

## Установка

Требуется Python 3.11 или новее.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Запуск

| Режим | 2D | 3D |
| --- | --- | --- |
| Расчёт с сохранением результатов | `python -m gas_condensation` | `python -m gas_condensation --3d` |
| Анимация в реальном времени | `python -m gas_condensation --live` | `python -m gas_condensation --3d --live` |

Графики и данные сохраняются в `results/`. Чтобы также открыть итоговые графики,
добавьте к команде расчёта `--show`. Пробел ставит анимацию на паузу,
а в 3D решётку можно поворачивать мышью.

Параметры заданы в [config.py](gas_condensation/config.py). Тесты запускаются
командой `python -m unittest discover -s tests -v`.

## Отчёт и сдача

- [Отчёт (PDF)](report/report.pdf)
- [Архив для сдачи (ZIP)](submission/gas-condensation-m9a.zip) в репозитории

Пересборка отчёта заново выполняет расчёты:

```bash
python -m pip install -r requirements-report.txt
python -m report.build_report
```
