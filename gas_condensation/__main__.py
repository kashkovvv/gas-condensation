"""Запуск расчёта: python -m gas_condensation. Анимация: с флагом --live."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import matplotlib

from .config import DEFAULT_SCAN, FIGURE_DPI
from .experiment import ExperimentResults, run_experiments
from .theory import ISING_TEMPERATURE


def save_summary(results: ExperimentResults, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("side", "particles", "temperature", "energy_per_site",
                         "energy_stderr", "heat_capacity_per_site", "heat_stderr",
                         "scaled_density_mode", "mode_stderr"))
        for point in results.points.values():
            writer.writerow((point.lattice.side, point.lattice.particles,
                             point.temperature,
                             point.energy.mean, point.energy.stderr,
                             point.heat_capacity.mean, point.heat_capacity.stderr,
                             point.scaled_mode.mean,
                             point.scaled_mode.stderr))


def main() -> None:
    parser = argparse.ArgumentParser(description='Проект М9А "Конденсация газа"')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="показать ход модели в окне")
    mode.add_argument("--show", action="store_true", help="открыть итоговые графики")
    options = parser.parse_args()
    if not (options.live or options.show):
        matplotlib.use("Agg")

    from matplotlib import pyplot as plt
    from .plots import create_figures, show_live

    if options.live:
        try:
            show_live()
        except (RuntimeError, ImportError) as error:
            parser.exit(1, f"{error}\n")
        return

    print("Расчёт при разных температурах. Занята половина ячеек.", flush=True)
    results = run_experiments(DEFAULT_SCAN)
    output = Path("results") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    output.mkdir(parents=True)
    save_summary(results, output / "summary.csv")
    metadata = {"parameters": asdict(results.parameters),
                "crossings": [asdict(item) for item in results.crossings],
                "onsager_temperature": ISING_TEMPERATURE}
    metadata_path = output / "parameters.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for name, figure in create_figures(results).items():
        figure.savefig(output / f"{name}.png", dpi=FIGURE_DPI)
        if not options.show:
            plt.close(figure)
    if results.crossings:
        for crossing in results.crossings:
            small, large = crossing.sizes
            print(f"M = {small} и {large}: T = {crossing.temperature:.3f}, "
                  f"диапазон оценок [{crossing.lower:.3f}, {crossing.upper:.3f}]")
    else:
        print("Кривые не пересеклись в заданном интервале.")
    print(f"Точное значение для бесконечной решётки: {ISING_TEMPERATURE:.6f}")
    print(f"Результаты сохранены в {output}")
    if options.show:
        plt.show()


if __name__ == "__main__":
    main()
