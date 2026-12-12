"""Запуск расчёта: python -m gas_condensation. Анимация: с флагом --live."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import matplotlib

from .config import DEFAULT_SCAN, FIGURE_DPI, SCAN_3D
from .experiment import ExperimentResults, run_experiments
from .theory import ISING_TEMPERATURE, ISING_TEMPERATURE_3D


def save_summary(results: ExperimentResults, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("side", "particles", "temperature", "energy_per_site",
                         "energy_stderr", "scaled_density_mode", "mode_stderr"))
        for point in results.points.values():
            energy = point.energy
            mode = point.scaled_mode
            writer.writerow((point.lattice.side, point.lattice.particles,
                             point.temperature, energy.mean, energy.stderr,
                             mode.mean, mode.stderr))


def main() -> None:
    parser = argparse.ArgumentParser(description='Проект М9А "Конденсация газа"')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="показать ход модели в окне")
    mode.add_argument("--show", action="store_true", help="открыть итоговые графики")
    parser.add_argument("--chemical-potential", action="store_true",
                        help="использовать переменное число частиц")
    parser.add_argument("--3d", dest="three_dimensional", action="store_true",
                        help="использовать кубическую решётку")
    options = parser.parse_args()
    parameters = SCAN_3D if options.three_dimensional else DEFAULT_SCAN
    if not (options.live or options.show):
        matplotlib.use("Agg")

    if options.chemical_potential:
        from .chemical import run_chemical_experiment, show_chemical_live

        if options.live:
            try:
                show_chemical_live(dimensions=parameters.dimensions)
            except (RuntimeError, ValueError, ImportError) as error:
                parser.exit(1, f"{error}\n")
        else:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
            suffix = "_3d_chemical" if options.three_dimensional else "_chemical"
            run_chemical_experiment(Path("results") / f"{timestamp}{suffix}",
                                    dimensions=parameters.dimensions, show=options.show)
        return

    from matplotlib import pyplot as plt
    from .plots import create_figures, show_live

    if options.live:
        try:
            show_live(dimensions=parameters.dimensions)
        except (RuntimeError, ImportError) as error:
            parser.exit(1, f"{error}\n")
        return

    lattice_name = "Кубическая" if options.three_dimensional else "Плоская"
    print(f"{lattice_name} решётка. Занята половина ячеек.", flush=True)
    results = run_experiments(parameters)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    suffix = "_3d" if options.three_dimensional else ""
    output = Path("results") / f"{timestamp}{suffix}"
    output.mkdir(parents=True)
    save_summary(results, output / "summary.csv")
    metadata: dict[str, object] = {
        "parameters": asdict(results.parameters),
        "crossings": [asdict(item) for item in results.crossings],
    }
    if options.three_dimensional:
        metadata["ising_temperature_estimate"] = ISING_TEMPERATURE_3D
    else:
        metadata["onsager_temperature"] = ISING_TEMPERATURE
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
    if options.three_dimensional:
        print(f"Численный ориентир для 3D: {ISING_TEMPERATURE_3D:.6f}")
    else:
        print(f"Точное значение для бесконечной решётки: {ISING_TEMPERATURE:.6f}")
    print(f"Результаты сохранены в {output}")
    if options.show:
        plt.show()


if __name__ == "__main__":
    main()
