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

Тесты запускаются командой `python -m unittest discover -s tests -v`.

Допзадание «Критическая точка» запускается с флагом `--chemical-potential`.
Добавьте `--3d` для куба, `--live` для анимации или `--show` для просмотра
итогового графика. Например, `python -m gas_condensation --3d --chemical-potential --live`
показывает кубы при разных `T` и `mu`, число частиц `N` и плотность. Обычный
расчёт сохраняет диаграмму и таблицы в `results/*_chemical/`.

## Параметры

Настройки находятся в [gas_condensation/config.py](gas_condensation/config.py).

- **Расчёт.** В `DEFAULT_SCAN` (2D) и `SCAN_3D` меняйте `sizes` для размеров
  решёток и `temperatures` для списка температур. Температуры для снимков
  и графиков выхода на равновесие должны входить в этот список.
- **Анимация.** В `LIVE_LATTICE` и `LIVE_LATTICE_3D` меняйте `side` (сторону
  решётки) и `particles` (число частиц). `LIVE_TEMPERATURES` и
  `LIVE_TEMPERATURES_3D` задают температуры панелей. Скорость обновления
  зависит от `LIVE_SWEEPS_PER_FRAME` и `LIVE_INTERVAL_MS` (с суффиксом `_3D` для куба).
- **Допзадание.** `CHEMICAL_SCAN` и `CHEMICAL_SCAN_3D` задают карту плотности
  и расчёты вблизи критической точки. `CHEMICAL_LIVE_*` задают панели и скорость
  анимации, суффикс `_3D` выбирает настройки куба.

## Отчёт

[Отчёт (PDF)](report/report.pdf)

XeLaTeX собирает отчёт из `report/report.tex` и готовых рисунков в
`report/figures/`.

Установка зависимостей в Ubuntu и Debian.

```bash
sudo apt install texlive-xetex texlive-latex-extra texlive-lang-cyrillic fonts-noto-core fonts-lmodern
```

Сборка из корня проекта.

```bash
sh report/build.sh
```
