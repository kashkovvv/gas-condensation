"""Параметры модели, численного эксперимента и демонстрации."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class LatticeParameters:
    """Квадратная или кубическая решётка с периодическими границами."""

    side: int
    particles: int
    dimensions: int = 2

    def __post_init__(self) -> None:
        if type(self.dimensions) is not int or self.dimensions not in (2, 3):
            raise ValueError("Размерность решётки должна быть 2 или 3")
        if type(self.side) is not int or self.side < 3:
            raise ValueError("Сторона решётки должна быть целым числом не меньше 3")
        if type(self.particles) is not int or not 1 <= self.particles < self.sites:
            raise ValueError("Требуется целое число частиц: 1 <= N < число ячеек")

    @property
    def sites(self) -> int:
        return int(self.side**self.dimensions)

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.side,) * self.dimensions


@dataclass(frozen=True)
class SamplingParameters:
    """Длина независимого прогона в свипах и шаг записи."""

    burn_in: int
    production: int
    sample_every: int

    def __post_init__(self) -> None:
        if (min(self.burn_in, self.production, self.sample_every) < 1
                or self.production < 2 * self.sample_every):
            raise ValueError("Требуются положительные длины и минимум два измерения")


@dataclass(frozen=True)
class ScanParameters:
    """Серия канонических экспериментов при половинном заполнении."""

    sizes: tuple[int, ...]
    temperatures: tuple[float, ...]
    sampling: SamplingParameters
    random_runs: int
    stripe_runs: int
    workers: int
    seed: int
    crossing_window: tuple[float, float]
    bootstrap_samples: int
    snapshot_temperatures: tuple[float, ...]
    convergence_temperatures: tuple[float, ...]
    dimensions: int = 2

    def __post_init__(self) -> None:
        if type(self.dimensions) is not int or self.dimensions not in (2, 3):
            raise ValueError("Размерность решётки должна быть 2 или 3")
        if (len(self.sizes) < 2 or tuple(sorted(set(self.sizes))) != self.sizes
                or any(size < 4 or size % 2 for size in self.sizes)):
            raise ValueError("Для серии нужны возрастающие чётные размеры M >= 4")
        if (len(self.temperatures) < 3
                or tuple(sorted(set(self.temperatures))) != self.temperatures):
            raise ValueError("Задайте не менее трёх возрастающих температур")
        for temperature in self.temperatures:
            check_temperature(temperature)
        low, high = self.crossing_window
        if sum(low <= value <= high for value in self.temperatures) < 2:
            raise ValueError("В интервале поиска нужны хотя бы две температуры")
        if any(value not in self.temperatures for value in
               self.snapshot_temperatures + self.convergence_temperatures):
            raise ValueError("Температуры иллюстраций должны входить в серию")
        if (self.random_runs < 2 or self.stripe_runs < 1
                or min(self.workers, self.bootstrap_samples) < 1):
            raise ValueError("Нужны два случайных запуска и один из плотного слоя")


def check_temperature(temperature: float) -> None:
    if not isfinite(temperature) or temperature < 0:
        raise ValueError("Температура должна быть конечной и неотрицательной")


DEFAULT_SCAN = ScanParameters(
    sizes=(12, 20, 32),
    temperatures=(0.36, 0.42, 0.48, 0.50, 0.52, 0.54, 0.55, 0.56, 0.57,
                  0.58, 0.59, 0.60, 0.62, 0.64, 0.68, 0.75, 0.85, 1.00),
    sampling=SamplingParameters(burn_in=1250, production=2500, sample_every=5),
    random_runs=4,
    stripe_runs=2,
    workers=6,
    seed=9142026,
    crossing_window=(0.48, 0.68),
    bootstrap_samples=1200,
    snapshot_temperatures=(0.36, 0.57, 1.00),
    convergence_temperatures=(0.36, 0.57),
)

SCAN_3D = ScanParameters(
    dimensions=3,
    sizes=(8, 10, 14),
    temperatures=(0.72, 0.90, 1.00, 1.04, 1.07, 1.09, 1.11, 1.13,
                  1.15, 1.17, 1.20, 1.25, 1.35, 1.50),
    sampling=SamplingParameters(burn_in=900, production=1500, sample_every=5),
    random_runs=3,
    stripe_runs=1,
    workers=6,
    seed=9142026,
    crossing_window=(1.00, 1.25),
    bootstrap_samples=1200,
    snapshot_temperatures=(0.72, 1.13, 1.50),
    convergence_temperatures=(0.72, 1.13),
)

CHECK_LATTICE = LatticeParameters(side=3, particles=4)
CHECK_CUBE = LatticeParameters(side=3, particles=2, dimensions=3)
CHECK_TEMPERATURES = (0.30, 0.55, 1.20)
CHECK_SAMPLING = SamplingParameters(burn_in=600, production=12000, sample_every=5)
CHECK_RUNS = 6

LIVE_LATTICE = LatticeParameters(side=64, particles=64 * 16)
LIVE_TEMPERATURES = (0.30, 0.42, 0.50, 0.54, 0.57, 0.60, 0.70, 1.00)
LIVE_SWEEPS_PER_FRAME = 1
LIVE_INTERVAL_MS = 10
LIVE_LATTICE_3D = LatticeParameters(side=14, particles=14**3 // 2, dimensions=3)
LIVE_TEMPERATURES_3D = (0.72, 1.13, 1.50)
LIVE_SWEEPS_PER_FRAME_3D = 4
LIVE_INTERVAL_MS_3D = 100
FIGURE_DPI = 180
