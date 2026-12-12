"""Допзадание М9А: фазовая диаграмма при переменном числе частиц."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # type: ignore[import-untyped]
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # type: ignore[import-untyped]
from numpy.typing import NDArray

from .config import (
    CHEMICAL_LIVE_INTERVAL_MS,
    CHEMICAL_LIVE_INTERVAL_MS_3D,
    CHEMICAL_LIVE_POTENTIALS,
    CHEMICAL_LIVE_POTENTIALS_3D,
    CHEMICAL_LIVE_SIDE,
    CHEMICAL_LIVE_SIDE_3D,
    CHEMICAL_LIVE_SWEEPS_PER_FRAME,
    CHEMICAL_LIVE_SWEEPS_PER_FRAME_3D,
    CHEMICAL_LIVE_TEMPERATURES,
    CHEMICAL_LIVE_TEMPERATURES_3D,
    CHEMICAL_SCAN,
    CHEMICAL_SCAN_3D,
    DEFAULT_SCAN,
    FIGURE_DPI,
    ChemicalScan,
    SamplingParameters,
)
from .experiment import downward_crossing
from .plots import (
    CELLS, NUMBER, PALETTE, draw_cube, play_live, temperature_text, update_cube,
)
from .theory import ISING_TEMPERATURE, ISING_TEMPERATURE_3D

FloatArray = NDArray[np.float64]
MAP_RUNS = 2
CRITICAL_RUNS = 6


class ChemicalGas:
    """Одновременно вести прогоны с разными T и mu."""

    def __init__(
        self, side: int, temperatures: FloatArray, potentials: FloatArray,
        runs: int, seed: int, *, dimensions: int = 2, random_start: bool = False,
    ) -> None:
        if dimensions not in (2, 3):
            raise ValueError("Размерность решётки должна быть 2 или 3")
        if side < 4 or side % 2:
            raise ValueError("Шахматное обновление требует чётную сторону не меньше 4")
        if (
            temperatures.ndim != 1 or temperatures.shape != potentials.shape
            or not temperatures.size or not np.isfinite(temperatures).all()
            or (temperatures <= 0).any() or not np.isfinite(potentials).all()
            or runs < 1
        ):
            raise ValueError("Задайте положительные T и конечные mu для всех панелей")

        lattice_shape = (side,) * dimensions
        sites = side**dimensions
        cells = np.arange(sites).reshape(lattice_shape)
        parity = np.indices(cells.shape).sum(axis=0) % 2
        groups = [cells[parity == color] for color in (0, 1)]
        neighbors = tuple(np.roll(cells, direction, axis=axis).ravel()
                          for axis in range(dimensions) for direction in (-1, 1))
        # Ячейки одного цвета не соседствуют и обновляются одновременно.
        self.groups = [(group, tuple(shifted[group] for shifted in neighbors))
                       for group in groups]
        with np.errstate(over="ignore"):
            local = potentials[:, None] + np.arange(2 * dimensions + 1)
            self.weights = 1 / (1 + np.exp(-local / temperatures[:, None]))
        self.conditions = np.arange(len(temperatures))[:, None, None]
        self.rng = np.random.default_rng(seed)
        self.update_shape = (len(temperatures), runs, sites // 2)
        self.sweeps = 0
        if random_start:
            self.state = self.rng.integers(
                0, 2, size=(len(temperatures), runs, sites), dtype=np.uint8,
            )
        else:
            # На линии симметрии чередуем пустые и заполненные состояния.
            coexistence = -dimensions
            dense = ((potentials[:, None] > coexistence)
                     | ((potentials[:, None] == coexistence)
                        & (np.arange(runs)[None, :] % 2 == 1)))
            self.state = np.repeat(dense[:, :, None], sites, axis=2).astype(np.uint8)

    def advance(self, sweeps: int) -> None:
        if sweeps < 0:
            raise ValueError("Число свипов должно быть неотрицательным")
        state = self.state
        for _ in range(sweeps):
            for group, neighbors in self.groups:
                first, *others = neighbors
                count = state[:, :, first]
                for neighbor in others:
                    count += state[:, :, neighbor]
                probability = self.weights[self.conditions, count]
                state[:, :, group] = self.rng.random(self.update_shape) < probability
        self.sweeps += sweeps


def sample_density(
    side: int, temperatures: FloatArray, potentials: FloatArray,
    sampling: SamplingParameters, runs: int, seed: int, *, dimensions: int = 2,
) -> FloatArray:
    """Вернуть плотности в порядке (замер, точка фазовой диаграммы, запуск)."""
    gas = ChemicalGas(side, temperatures, potentials, runs, seed, dimensions=dimensions)
    gas.advance(sampling.burn_in)
    samples = np.empty((sampling.production // sampling.sample_every,
                        len(temperatures), runs))
    for row in samples:
        gas.advance(sampling.sample_every)
        row[:] = gas.state.mean(axis=-1)
    return samples


def show_chemical_live(dimensions: int = 2) -> None:
    """Показать переменное число частиц при разных T и mu."""
    cube = dimensions == 3
    temperatures = np.asarray(
        CHEMICAL_LIVE_TEMPERATURES_3D if cube else CHEMICAL_LIVE_TEMPERATURES,
    )
    potentials = np.asarray(
        CHEMICAL_LIVE_POTENTIALS_3D if cube else CHEMICAL_LIVE_POTENTIALS,
    )
    side = CHEMICAL_LIVE_SIDE_3D if cube else CHEMICAL_LIVE_SIDE
    sweeps = (CHEMICAL_LIVE_SWEEPS_PER_FRAME_3D if cube
              else CHEMICAL_LIVE_SWEEPS_PER_FRAME)
    interval = CHEMICAL_LIVE_INTERVAL_MS_3D if cube else CHEMICAL_LIVE_INTERVAL_MS
    rows, columns = len(temperatures), len(potentials)
    panel_ts = np.repeat(temperatures, columns)
    panel_mus = np.tile(potentials, rows)
    gas = ChemicalGas(side, panel_ts, panel_mus, runs=1,
                      seed=DEFAULT_SCAN.seed, dimensions=dimensions, random_start=True)
    states = gas.state[:, 0].reshape(-1, *((side,) * dimensions))
    size = (3.2 * columns + 0.5, 3.25 * rows + 0.7) if cube else (
        2.7 * columns + 0.5, 2.55 * rows + 0.6)
    subplot_options = {"projection": "3d"} if cube else {}
    fig, axes = plt.subplots(rows, columns, squeeze=False, layout="constrained",
                             figsize=size, subplot_kw=subplot_options)
    title = fig.suptitle("", fontsize=13)

    def density_label(state: NDArray[np.uint8]) -> str:
        count = int(state.sum())
        density = f"{count / state.size:.3f}".replace(".", "{,}")
        return rf"$N={count},\quad \rho={density}$"

    images = []
    labels = []
    for ax, state, temp, mu in zip(axes.flat, states, panel_ts, panel_mus, strict=True):
        if isinstance(ax, Axes3D):
            images.append(draw_cube(ax, state))
            labels.append(ax.text2D(0.5, 0.02, density_label(state),
                                    ha="center", transform=ax.transAxes))
        else:
            images.append(ax.imshow(
                state, cmap=CELLS, vmin=0, vmax=1,
                interpolation="antialiased", interpolation_stage="rgba",
            ))
            ax.set(xticks=[], yticks=[])
            labels.append(ax.set_xlabel(density_label(state)))
        mu_text = f"{mu:g}".replace(".", "{,}")
        ax.set_title(rf"{temperature_text(temp)}   $\mu={mu_text}$")

    def set_title(paused: bool) -> None:
        hint = "пробел продолжает расчёт" if paused else "пробел ставит на паузу"
        caption = f"Газ {dimensions}D | Свипы: {gas.sweeps} | {hint}"
        if cube:
            caption += "\nТемнее = больше занятых соседних ячеек"
        title.set_text(caption)

    def step() -> None:
        gas.advance(sweeps)
        for state, image, label in zip(states, images, labels, strict=True):
            if isinstance(image, Poly3DCollection):
                update_cube(image, state)
            else:
                image.set_data(state)
            label.set_text(density_label(state))

    play_live(fig, interval, step, set_title)


def binder_cumulants(density: FloatArray) -> FloatArray:
    """Оценка по каждому запуску для величины m = 2 * density - 1."""
    square = (2 * density - 1)**2
    second = square.mean(axis=0)
    # При строго нулевом m во всех замерах отношение моментов не определено.
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 - (square**2).mean(axis=0) / (3 * second**2)


def run_chemical_experiment(
    output: Path, dimensions: int = 2, *, show: bool = False,
) -> None:
    scan = CHEMICAL_SCAN_3D if dimensions == 3 else CHEMICAL_SCAN
    temperatures = np.asarray(scan.map_temperatures)
    potentials = np.asarray(scan.potentials)
    critical_ts = np.asarray(scan.critical_temperatures)
    coexistence = scan.coexistence_potential
    line = scan.potentials.index(coexistence)
    print(f"Считаем карту плотности в {dimensions}D.", flush=True)
    density_samples = sample_density(
        scan.map_side, np.repeat(temperatures, len(potentials)),
        np.tile(potentials, len(temperatures)), scan.map_sampling,
        MAP_RUNS, DEFAULT_SCAN.seed, dimensions=dimensions,
    ).reshape(-1, len(temperatures), len(potentials), MAP_RUNS)
    density = density_samples.mean(axis=(0, 3))
    # В конечной системе симметрия задаёт среднее на линии сосуществования.
    density[:, line] = 0.5

    means, errors = [], []
    for side in scan.critical_sizes:
        print(f"Измеряем кумулянт при mu = {coexistence:g}, M = {side}.", flush=True)
        samples = sample_density(
            side, critical_ts, np.full_like(critical_ts, coexistence),
            scan.critical_sampling, CRITICAL_RUNS, DEFAULT_SCAN.seed + side,
            dimensions=dimensions,
        )
        values = binder_cumulants(samples)
        means.append(values.mean(axis=1))
        errors.append(values.std(axis=1, ddof=1) / np.sqrt(CRITICAL_RUNS))
    crossings = []
    size_pairs = zip(scan.critical_sizes[:-1], scan.critical_sizes[1:], strict=True)
    for index, (small, large) in enumerate(size_pairs):
        crossing = downward_crossing(critical_ts, means[index + 1] - means[index])
        if crossing is not None:
            crossings.append((small, large, crossing))
            print(f"M = {small} и {large}: T = {crossing:.4f}")
    critical = float(np.mean([item[2] for item in crossings])) if crossings else None
    if critical is not None:
        print(f"Критическая точка: mu = {coexistence:g}, T ~= {critical:.4f}")
    else:
        print("Пересечение кривых не найдено на заданном интервале температур.")

    output.mkdir(parents=True)
    with (output / "density.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("temperature", "chemical_potential", "mean_density"))
        for temperature, row in zip(temperatures, density, strict=True):
            for potential, value in zip(potentials, row, strict=True):
                writer.writerow((temperature, potential, value))
    with (output / "binder.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("side", "temperature", "binder", "binder_stderr"))
        series = zip(scan.critical_sizes, means, errors, strict=True)
        for side, mean, error in series:
            for temp, value, stderr in zip(critical_ts, mean, error, strict=True):
                writer.writerow((side, temp, value, stderr))
    crossing_path = output / "critical_point.csv"
    with crossing_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("small_side", "large_side", "chemical_potential",
                         "temperature"))
        for small, large, crossing in crossings:
            writer.writerow((small, large, coexistence, crossing))

    figure = phase_diagram(scan, density_samples, density, means, errors, critical)
    figure.savefig(output / "chemical_phase.png", dpi=FIGURE_DPI)
    print(f"Результаты сохранены в {output}")
    if show:
        plt.show()
    plt.close(figure)


def phase_diagram(
    scan: ChemicalScan, density_samples: FloatArray, density: FloatArray,
    means: list[FloatArray], errors: list[FloatArray], critical: float | None,
) -> Figure:
    temperatures = np.asarray(scan.map_temperatures)
    potentials = np.asarray(scan.potentials)
    critical_ts = np.asarray(scan.critical_temperatures)
    coexistence = scan.coexistence_potential
    line = scan.potentials.index(coexistence)
    benchmark = ISING_TEMPERATURE_3D if scan.dimensions == 3 else ISING_TEMPERATURE
    coexistence_label = rf"$\mu={coexistence:g}$"
    fig = plt.figure(figsize=(10.2, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.03, 1))
    phase = fig.add_subplot(grid[:, 0])
    binder = fig.add_subplot(grid[0, 1])
    histogram = fig.add_subplot(grid[1, 1])
    chart = phase.pcolormesh(potentials, temperatures, density, shading="nearest",
                             cmap="RdBu", vmin=0.0, vmax=1.0, rasterized=True)
    fig.colorbar(chart, ax=phase, label=r"Средняя плотность $\langle \rho \rangle$",
                 format=NUMBER)
    if critical is not None:
        phase.vlines(coexistence, temperatures.min(), critical,
                     color="#222222", label="Линия сосуществования")
        phase.scatter(coexistence, critical, s=32,
                      color="#222222", label="Критическая точка")
        phase.legend(loc="upper left", fontsize=9)
    phase.set(xlabel=r"Химический потенциал $\mu$", ylabel="Температура $T$",
              title="Фазовая диаграмма", xlim=(potentials.min(), potentials.max()),
              ylim=(temperatures.min(), temperatures.max()))
    series = zip(scan.critical_sizes, means, errors, strict=True)
    for index, (side, mean, error) in enumerate(series):
        color = PALETTE[index % len(PALETTE)]
        binder.errorbar(critical_ts, mean, yerr=error, color=color, marker="o",
                        ms=3, capsize=2, label=f"$M={side}$")
    binder.axvline(benchmark, color="#555555", linestyle="--", linewidth=1)
    binder.set(xlabel="Температура $T$", ylabel="Кумулянт $U$",
               title=f"Срез при {coexistence_label}")
    binder.legend(fontsize=9, ncols=3, loc="lower left")
    for temp, color in zip(scan.histogram_temperatures, PALETTE[:2], strict=True):
        index = int(np.argmin(np.abs(temperatures - temp)))
        values = density_samples[:, index, line].ravel()
        # Отражаем замеры по симметрии, чтобы у фаз был равный вес.
        values = np.concatenate((values, 1 - values))
        label = f"{temperatures[index]:.2f}".replace(".", "{,}")
        histogram.hist(
            values, bins=35, range=(0, 1), density=True, histtype="step",
            color=color, linewidth=1.6, label=f"$T={label}$",
        )
    histogram.set(xlabel=r"Плотность $\rho$", ylabel="Плотность вероятности",
                  title=f"Колебания плотности при {coexistence_label}", xlim=(0, 1))
    histogram.legend(fontsize=9, loc="upper center", ncols=2)
    for axes in (phase, binder, histogram):
        axes.xaxis.set_major_formatter(NUMBER)
        axes.yaxis.set_major_formatter(NUMBER)
    for axes in (binder, histogram):
        axes.grid(alpha=0.23)
    return fig
