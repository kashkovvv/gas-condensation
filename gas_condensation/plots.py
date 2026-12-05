"""Графики равновесия и анимация обменов на решётке."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.backend_bases import KeyEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.mplot3d import Axes3D  # type: ignore[import-untyped]
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # type: ignore[import-untyped]
from numpy.typing import NDArray

from .config import (
    DEFAULT_SCAN,
    LIVE_INTERVAL_MS,
    LIVE_INTERVAL_MS_3D,
    LIVE_LATTICE,
    LIVE_LATTICE_3D,
    LIVE_SWEEPS_PER_FRAME,
    LIVE_SWEEPS_PER_FRAME_3D,
    LIVE_TEMPERATURES,
    LIVE_TEMPERATURES_3D,
)
from .experiment import ExperimentResults
from .lattice import LatticeGas
from .theory import (
    ISING_TEMPERATURE,
    ISING_TEMPERATURE_3D,
    density_scale_exponent,
    hot_energy_per_site,
    stripe_energy_per_site,
)

PALETTE = ("#508285", "#37649b", "#9d503a")
CELLS = ListedColormap(("#f3f5f6", "#224e70"))
NUMBER = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))
CUBE_COLORS = LinearSegmentedColormap.from_list(
    "occupied_neighbors", ("#c5dfed", "#659cc3", "#193f60"),
)
# Грани единичного кубика в порядке -x, +x, -y, +y, -z, +z.
CUBE_FACES = np.array([
    [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)],
    [(1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)],
    [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)],
    [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)],
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
    [(0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)],
])
FACE_LIGHT = (0.90, 1.05, 0.96, 0.83, 0.78, 1.16)


def temperature_text(temperature: float) -> str:
    value = f"{temperature:.2f}".replace(".", "{,}")
    return f"$T={value}$"


def update_cube(picture: Poly3DCollection, state: NDArray[np.uint8]) -> None:
    """Обновить открытые грани и цвет по числу занятых соседей."""
    cells = state.transpose(2, 1, 0)
    occupied = cells.astype(bool)
    # Для цвета учитываем переход через край, как в самой модели.
    neighbors = np.zeros_like(cells)
    for axis in range(3):
        neighbors += np.roll(cells, 1, axis=axis) + np.roll(cells, -1, axis=axis)
    colors_by_cell = CUBE_COLORS(neighbors / 6)

    # Куб на рисунке ограничен рамкой. На её границах грани остаются видимыми.
    filled = np.pad(occupied, 1)
    adjacent = (filled[:-2, 1:-1, 1:-1], filled[2:, 1:-1, 1:-1],
                filled[1:-1, :-2, 1:-1], filled[1:-1, 2:, 1:-1],
                filled[1:-1, 1:-1, :-2], filled[1:-1, 1:-1, 2:])
    faces, colors = [], []
    for offsets, light, neighbor in zip(CUBE_FACES, FACE_LIGHT, adjacent, strict=True):
        exposed = occupied & ~neighbor
        faces.append(np.argwhere(exposed)[:, None, :] + offsets)
        face_colors = colors_by_cell[exposed]
        face_colors[:, :3] = np.minimum(face_colors[:, :3] * light, 1)
        colors.append(face_colors)
    picture.set_verts(np.concatenate(faces))
    picture.set_facecolor(np.concatenate(colors))


def draw_cube(ax: Axes3D, state: NDArray[np.uint8]) -> Poly3DCollection:
    """Показать занятые ячейки цельными кубиками."""
    picture = Poly3DCollection([], edgecolors="none", antialiased=False)
    update_cube(picture, state)
    ax.add_collection3d(picture)

    side = state.shape[0]
    limits = (0, side)
    ax.set(xlim=limits, ylim=limits, zlim=limits)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")
    ax.view_init(elev=27, azim=-55)
    ax.set_axis_off()
    frame = {"color": "#bdcbd5", "linewidth": 0.65}
    for x in limits:
        ax.plot([x] * 5, [0, side, side, 0, 0], [0, 0, side, side, 0], **frame)
    for y in limits:
        for z in limits:
            ax.plot(limits, [y, y], [z, z], **frame)
    return picture


def transition_figure(results: ExperimentResults) -> Figure:
    """Сравнение длинноволновых мод и теплоёмкости для нескольких M."""
    fig, (mode_ax, heat_ax) = plt.subplots(2, 1, figsize=(7.1, 5.3), sharex=True,
                                           layout="constrained")
    dimensions = results.parameters.dimensions
    if dimensions == 2:
        benchmark = ISING_TEMPERATURE
        benchmark_label = "Точное значение Онзагера"
        exponent = "1/4"
    else:
        benchmark = ISING_TEMPERATURE_3D
        benchmark_label = "Численная оценка для 3D"
        exponent = f"{density_scale_exponent(dimensions):.3f}".replace(".", "{,}")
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
        ax.axvline(benchmark, color="#546470", linestyle="--", linewidth=1,
                   label=benchmark_label)
        ax.grid(alpha=0.25)
        ax.yaxis.set_major_formatter(NUMBER)
    mode_ax.set_ylabel(rf"$M^{{{exponent}}}\langle Q \rangle$")
    heat_ax.set_ylabel(rf"$c = \mathrm{{Var}}(E)/(M^{dimensions} T^2)$")
    heat_ax.set_xlabel("Температура $T$")
    heat_ax.xaxis.set_major_formatter(NUMBER)
    mode_ax.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.95)
    return fig


def equilibrium_figure(results: ExperimentResults) -> Figure:
    """Конфигурации после расчёта и средняя энергия крупнейшей решётки."""
    side = results.parameters.sizes[-1]
    dimensions = results.parameters.dimensions
    temperatures = results.parameters.snapshot_temperatures
    points = results.curve(side)
    if not temperatures:
        raise ValueError("Для рисунка нужна хотя бы одна температура снимка")
    fig = plt.figure(figsize=(7.1, 5.0), layout="constrained")
    grid = fig.add_gridspec(2, len(temperatures), height_ratios=(1, 1.12))
    for index, temperature in enumerate(temperatures):
        state = results.points[side, temperature].chains[0].last_state
        if dimensions == 3:
            ax = fig.add_subplot(grid[0, index], projection="3d")
            draw_cube(ax, state)
        else:
            ax = fig.add_subplot(grid[0, index])
            ax.imshow(state, cmap=CELLS, vmin=0, vmax=1, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_color("#bbc8d0")
        ax.set_title(temperature_text(temperature), fontsize=10)
    ax = fig.add_subplot(grid[1, :])
    ax.errorbar([point.temperature for point in points],
                [point.energy.mean for point in points],
                yerr=[point.energy.stderr for point in points],
                color="#224e70", marker="o", ms=3, lw=1.4, capsize=2,
                label="Монте-Карло")
    ax.axhline(hot_energy_per_site(points[0].lattice), color="#6a7b86",
               linestyle="--", lw=1.1, label=r"$T \to \infty$")
    cold_label = r"$T \to 0$" if dimensions == 2 else "Плотный слой"
    ax.axhline(stripe_energy_per_site(side, dimensions), color="#9d503a",
               linestyle=":", lw=1.2, label=cold_label)
    ax.set(xlabel="Температура $T$",
           ylabel=rf"Энергия на ячейку $\langle E\rangle/M^{dimensions}$")
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(NUMBER)
    ax.yaxis.set_major_formatter(NUMBER)
    ax.legend(loc="center right", framealpha=0.95, fontsize=8.5)
    return fig


def convergence_figure(results: ExperimentResults) -> Figure:
    """Энергия по ходу цепи при случайном и полосовом стартах."""
    parameters = results.parameters
    side = parameters.sizes[-1]
    dimensions = parameters.dimensions
    temperatures = parameters.convergence_temperatures
    fig, axes = plt.subplots(1, len(temperatures), figsize=(7.1, 2.45),
                             sharey=True, squeeze=False, layout="constrained")
    layer_label = "Из полосы" if dimensions == 2 else "Из слоя"
    starts = ((False, "#37649b", "Случайный"), (True, "#9d503a", layer_label))
    for ax, temperature in zip(axes[0], temperatures, strict=True):
        point = results.points[side, temperature]
        for stripe, color, label in starts:
            chains = [run for run in point.chains if run.settings.stripe == stripe]
            sweeps = chains[0].sweeps
            average = np.mean([chain.energy for chain in chains], axis=0)
            energy = average / point.lattice.sites
            # Усреднение для рисунка по неперекрывающимся временным блокам.
            blocks = np.array_split(np.arange(len(sweeps)), min(130, len(sweeps)))
            ax.plot([sweeps[block].mean() for block in blocks],
                    [energy[block].mean() for block in blocks], color=color,
                    lw=1.1, label=label)
        ax.axvline(parameters.sampling.burn_in, color="#6a7b86", ls="--", lw=1)
        ax.set(title=temperature_text(temperature), xlabel="Свипы")
        ax.grid(alpha=0.23)
        ax.yaxis.set_major_formatter(NUMBER)
    axes[0, 0].set_ylabel(f"Энергия на ячейку $E/M^{dimensions}$")
    axes[0, 0].legend(fontsize=8, loc="best")
    return fig


def create_figures(results: ExperimentResults) -> dict[str, Figure]:
    figures = {"transition": transition_figure(results)}
    if results.parameters.snapshot_temperatures:
        figures["equilibrium"] = equilibrium_figure(results)
    if results.parameters.convergence_temperatures:
        figures["convergence"] = convergence_figure(results)
    return figures


def show_live(dimensions: int = 2) -> None:
    """Обновлять конфигурации по мере вычисления одной и той же модели."""
    cube = dimensions == 3
    lattice = LIVE_LATTICE_3D if cube else LIVE_LATTICE
    temperatures = LIVE_TEMPERATURES_3D if cube else LIVE_TEMPERATURES
    sweeps_per_frame = LIVE_SWEEPS_PER_FRAME_3D if cube else LIVE_SWEEPS_PER_FRAME
    interval = LIVE_INTERVAL_MS_3D if cube else LIVE_INTERVAL_MS
    panel_count = len(temperatures)
    if not panel_count:
        raise RuntimeError("Укажите хотя бы одну температуру для анимации в config.py")
    columns = min(4, panel_count)
    rows = (panel_count + columns - 1) // columns
    size = (3.4 * columns + 0.5, 3.3 * rows + 0.6) if cube else (
        2.7 * columns + 0.5, 2.55 * rows + 0.6)
    subplot_options = {"projection": "3d"} if cube else {}
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False,
                             layout="constrained", subplot_kw=subplot_options)
    if type(fig.canvas) is FigureCanvasAgg or plt.get_backend().lower() in {
        "pdf", "svg", "ps", "pgf", "template", "cairo",
    }:
        plt.close(fig)
        raise RuntimeError("Для анимации нужен графический бэкенд, например TkAgg")

    panels = axes.flat[:panel_count]
    for unused in axes.flat[panel_count:]:
        unused.remove()
    title = fig.suptitle("", fontsize=13)
    gases = [LatticeGas(lattice, temperature, DEFAULT_SCAN.seed + index)
             for index, temperature in enumerate(temperatures)]
    paused = False

    def update_title() -> None:
        sweeps = gases[0].attempts // lattice.sites
        hint = "пробел продолжает расчёт" if paused else "пробел ставит на паузу"
        model = "Конденсация газа, 3D" if cube else "Конденсация газа"
        caption = f"{model} | Свипы: {sweeps} | {hint}"
        if cube:
            caption += "\nТемнее = больше занятых соседних ячеек"
        title.set_text(caption)

    def energy_label(gas: LatticeGas) -> str:
        energy = f"{gas.energy / gas.parameters.sites:.3f}".replace(".", ",")
        return f"$E/M^{dimensions}$ = {energy}"

    images = []
    statuses = []
    for ax, gas in zip(panels, gases, strict=True):
        if isinstance(ax, Axes3D):
            images.append(draw_cube(ax, gas.snapshot()))
            statuses.append(ax.text2D(0.5, -0.02, energy_label(gas), ha="center",
                                      va="top", transform=ax.transAxes))
        else:
            # При уменьшении картинки цвет пикселя зависит от нескольких ячеек.
            images.append(ax.imshow(
                gas.snapshot(), cmap=CELLS, vmin=0, vmax=1,
                interpolation="antialiased", interpolation_stage="rgba",
            ))
            statuses.append(ax.set_xlabel(energy_label(gas)))
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_title(temperature_text(gas.temperature))
    update_title()

    def update(_: int) -> None:
        for gas, picture, status in zip(gases, images, statuses, strict=True):
            gas.advance(sweeps_per_frame)
            snapshot = gas.snapshot()
            if isinstance(picture, Poly3DCollection):
                update_cube(picture, snapshot)
            else:
                picture.set_data(snapshot)
            status.set_text(energy_label(gas))
        update_title()

    animation = FuncAnimation(fig, update, init_func=lambda: None,
                              interval=interval, cache_frame_data=False)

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
