"""Графики равновесия и анимация обменов на решётке."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.backend_bases import KeyEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from .config import (
    DEFAULT_SCAN,
    LIVE_INTERVAL_MS,
    LIVE_LATTICE,
    LIVE_SWEEPS_PER_FRAME,
    LIVE_TEMPERATURES,
)
from .experiment import ExperimentResults
from .lattice import LatticeGas
from .theory import ISING_TEMPERATURE, hot_energy_per_site, stripe_energy_per_site

PALETTE = ("#508285", "#37649b", "#9d503a")
CELLS = ListedColormap(("#f3f5f6", "#224e70"))
NUMBER = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))


def temperature_text(temperature: float) -> str:
    value = f"{temperature:.2f}".replace(".", "{,}")
    return f"$T={value}$"


def transition_figure(results: ExperimentResults) -> Figure:
    """Сравнение длинноволновых мод и теплоёмкости для нескольких M."""
    fig, (mode_ax, heat_ax) = plt.subplots(2, 1, figsize=(7.1, 5.3), sharex=True,
                                           layout="constrained")
    for index, side in enumerate(results.parameters.sizes):
        points = results.curve(side)
        options = dict(color=PALETTE[index % len(PALETTE)], marker="o",
                       markersize=3.0, linewidth=1.35, capsize=2)
        temperatures = [point.temperature for point in points]
        modes = [point.scaled_mode for point in points]
        heats = [point.heat_capacity for point in points]
        mode_ax.errorbar(temperatures, [item.mean for item in modes],
                         yerr=[item.stderr for item in modes], label=f"$M={side}$",
                         **options)
        heat_ax.errorbar(temperatures, [item.mean for item in heats],
                         yerr=[item.stderr for item in heats], **options)
    for ax in (mode_ax, heat_ax):
        ax.axvline(ISING_TEMPERATURE, color="#546470", linestyle="--", linewidth=1,
                   label="Точное значение Онзагера")
        ax.grid(alpha=0.25)
        ax.yaxis.set_major_formatter(NUMBER)
    mode_ax.set_ylabel(r"$M^{1/4}\langle Q \rangle$")
    heat_ax.set_ylabel(r"$c = \mathrm{Var}(E)/(M^2 T^2)$")
    heat_ax.set_xlabel("Температура $T$")
    heat_ax.xaxis.set_major_formatter(NUMBER)
    mode_ax.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.95)
    return fig


def equilibrium_figure(results: ExperimentResults) -> Figure:
    """Конфигурации после расчёта и средняя энергия крупнейшей решётки."""
    side = results.parameters.sizes[-1]
    temperatures = results.parameters.snapshot_temperatures
    points = results.curve(side)
    if not temperatures:
        raise ValueError("Для рисунка нужна хотя бы одна температура снимка")
    fig = plt.figure(figsize=(7.1, 5.0), layout="constrained")
    grid = fig.add_gridspec(2, len(temperatures), height_ratios=(1, 1.12))
    for index, temperature in enumerate(temperatures):
        ax = fig.add_subplot(grid[0, index])
        state = results.points[side, temperature].chains[0].last_state
        ax.imshow(state, cmap=CELLS, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(temperature_text(temperature), fontsize=10)
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color("#bbc8d0")
    ax = fig.add_subplot(grid[1, :])
    ax.errorbar([point.temperature for point in points],
                [point.energy.mean for point in points],
                yerr=[point.energy.stderr for point in points],
                color="#224e70", marker="o", ms=3, lw=1.4, capsize=2,
                label="Монте-Карло")
    ax.axhline(hot_energy_per_site(points[0].lattice), color="#6a7b86",
               linestyle="--", lw=1.1, label=r"$T \to \infty$")
    ax.axhline(stripe_energy_per_site(side), color="#9d503a",
               linestyle=":", lw=1.2, label=r"$T \to 0$")
    ax.set(xlabel="Температура $T$", ylabel=r"Энергия на ячейку $\langle E\rangle/M^2$")
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(NUMBER)
    ax.yaxis.set_major_formatter(NUMBER)
    ax.legend(loc="center right", framealpha=0.95, fontsize=8.5)
    return fig


def convergence_figure(results: ExperimentResults) -> Figure:
    """Энергия по ходу цепи при случайном и полосовом стартах."""
    parameters = results.parameters
    side = parameters.sizes[-1]
    temperatures = parameters.convergence_temperatures
    fig, axes = plt.subplots(1, len(temperatures), figsize=(7.1, 2.45),
                             sharey=True, squeeze=False, layout="constrained")
    starts = ((False, "#37649b", "Случайный"), (True, "#9d503a", "Из полосы"))
    for ax, temperature in zip(axes[0], temperatures, strict=True):
        point = results.points[side, temperature]
        for stripe, color, label in starts:
            chains = [run for run in point.chains if run.settings.stripe == stripe]
            sweeps = chains[0].sweeps
            smoothed = np.mean([chain.energy for chain in chains], axis=0) / side**2
            # Усреднение для рисунка по неперекрывающимся временным блокам.
            blocks = np.array_split(np.arange(len(sweeps)), min(130, len(sweeps)))
            ax.plot([sweeps[block].mean() for block in blocks],
                    [smoothed[block].mean() for block in blocks], color=color,
                    lw=1.1, label=label)
        ax.axvline(parameters.sampling.burn_in, color="#6a7b86", ls="--", lw=1)
        ax.set(title=temperature_text(temperature), xlabel="Свипы")
        ax.grid(alpha=0.23)
        ax.yaxis.set_major_formatter(NUMBER)
    axes[0, 0].set_ylabel(r"Энергия на ячейку $E/M^2$")
    axes[0, 0].legend(fontsize=8, loc="best")
    return fig


def create_figures(results: ExperimentResults) -> dict[str, Figure]:
    figures = {"transition": transition_figure(results)}
    if results.parameters.snapshot_temperatures:
        figures["equilibrium"] = equilibrium_figure(results)
    if results.parameters.convergence_temperatures:
        figures["convergence"] = convergence_figure(results)
    return figures


def show_live() -> None:
    """Обновлять конфигурации по мере вычисления одной и той же модели."""
    panel_count = len(LIVE_TEMPERATURES)
    if not panel_count:
        raise RuntimeError("Укажите хотя бы одну температуру для анимации в config.py")
    columns = min(4, panel_count)
    rows = (panel_count + columns - 1) // columns
    size = (2.7 * columns + 0.5, 2.55 * rows + 0.6)
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False,
                             layout="constrained")
    if type(fig.canvas) is FigureCanvasAgg or plt.get_backend().lower() in {
        "pdf", "svg", "ps", "pgf", "template", "cairo",
    }:
        plt.close(fig)
        raise RuntimeError("Для анимации нужен графический бэкенд, например TkAgg")

    panels = axes.flat[:panel_count]
    for unused in axes.flat[panel_count:]:
        unused.remove()
    title = fig.suptitle("", fontsize=13)
    gases = [LatticeGas(LIVE_LATTICE, temperature, DEFAULT_SCAN.seed + index)
             for index, temperature in enumerate(LIVE_TEMPERATURES)]
    paused = False

    def update_title() -> None:
        sweeps = gases[0].attempts // LIVE_LATTICE.sites
        hint = "пробел продолжает расчёт" if paused else "пробел ставит на паузу"
        title.set_text(f"Конденсация газа | Свипы: {sweeps} | {hint}")

    def energy_label(gas: LatticeGas) -> str:
        energy = f"{gas.energy / gas.parameters.sites:.3f}".replace(".", ",")
        return f"$E/M^2$ = {energy}"

    images = []
    statuses = []
    for ax, gas in zip(panels, gases, strict=True):
        # При уменьшении картинки цвет пикселя зависит от нескольких ячеек.
        images.append(ax.imshow(
            gas.snapshot(), cmap=CELLS, vmin=0, vmax=1,
            interpolation="antialiased", interpolation_stage="rgba",
        ))
        statuses.append(ax.set_xlabel(energy_label(gas)))
        ax.set_title(temperature_text(gas.temperature))
        ax.set_xticks([])
        ax.set_yticks([])
    update_title()

    def update(_: int) -> None:
        for gas, picture, status in zip(gases, images, statuses, strict=True):
            gas.advance(LIVE_SWEEPS_PER_FRAME)
            picture.set_data(gas.snapshot())
            status.set_text(energy_label(gas))
        update_title()

    animation = FuncAnimation(fig, update, init_func=lambda: None,
                              interval=LIVE_INTERVAL_MS, cache_frame_data=False)

    def toggle(event: KeyEvent) -> None:
        nonlocal paused
        if event.key == " ":
            if paused:
                animation.resume()
            else:
                animation.pause()
            paused = not paused
            update_title()
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", toggle)
    plt.show()
