"""Параметры модели, численного эксперимента и демонстрации."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class LatticeParameters:
    """Квадратная или кубическая решётка с периодическими границами."""

    side: int  # Число ячеек вдоль одной стороны.
    particles: int  # Число занятых ячеек, от 1 до side**dimensions - 1.
    dimensions: int = 2  # 2 для квадрата, 3 для куба.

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

    # Один свип: по одной попытке переноса на ячейку в среднем.
    burn_in: int  # Свипы перед основными замерами, чтобы система успела установиться.
    production: int  # Сколько свипов длится основной участок с замерами.
    sample_every: int  # Сколько свипов проходит между соседними замерами.

    def __post_init__(self) -> None:
        if (min(self.burn_in, self.production, self.sample_every) < 1
                or self.production < 2 * self.sample_every):
            raise ValueError("Требуются положительные длины и минимум два измерения")


@dataclass(frozen=True)
class ScanParameters:
    """Серия расчётов при половинном заполнении решётки."""

    sizes: tuple[int, ...]  # Возрастающие чётные длины стороны, не меньше 4.
    temperatures: tuple[float, ...]  # Возрастающие температуры в единицах модели.
    sampling: SamplingParameters  # Длительность и шаг замеров в каждом запуске.
    # Число запусков для каждой пары размера и температуры.
    random_runs: int  # Из случайной расстановки.
    stripe_runs: int  # Из плотной полосы или слоя.
    workers: int  # Число параллельных процессов. При 1 запуски идут по очереди.
    seed: int  # Начальное число генератора для воспроизводимости результатов.
    crossing_window: tuple[float, float]  # Границы поиска пересечения кривых.
    bootstrap_samples: int  # Число повторных выборок для оценки разброса пересечений.
    snapshot_temperatures: tuple[float, ...]  # Температуры снимков решётки.
    # При этих температурах строятся графики выхода на равновесие.
    convergence_temperatures: tuple[float, ...]
    dimensions: int = 2  # 2 для квадрата, 3 для куба.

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


# Основная серия на квадратных решётках.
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

# Основная серия на кубических решётках.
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

# Малые решётки для проверки Монте-Карло полным перебором.
CHECK_LATTICE = LatticeParameters(side=3, particles=4)
CHECK_CUBE = LatticeParameters(side=3, particles=2, dimensions=3)
# Температуры проверки 2D. В отчёте для 3D берутся температуры снимков SCAN_3D.
CHECK_TEMPERATURES = (0.30, 0.55, 1.20)
CHECK_SAMPLING = SamplingParameters(burn_in=600, production=12000, sample_every=5)
CHECK_RUNS = 6  # Число случайных запусков на одну температуру.


@dataclass(frozen=True)
class ChemicalScan:
    """Карта плотности и температурный скан на линии сосуществования."""

    dimensions: int
    map_side: int  # Чётная сторона для шахматного обновления.
    potentials: tuple[float, ...]  # Включает -2 в 2D или -3 в 3D.
    map_temperatures: tuple[float, ...]
    map_sampling: SamplingParameters
    critical_sizes: tuple[int, ...]  # Стороны решёток для пересечения кривых.
    critical_temperatures: tuple[float, ...]
    critical_sampling: SamplingParameters
    histogram_temperatures: tuple[float, float]  # Ниже и выше перехода.

    @property
    def coexistence_potential(self) -> float:
        return -float(self.dimensions)


CHEMICAL_SCAN = ChemicalScan(
    dimensions=2,
    map_side=16,
    potentials=(-2.4, -2.3, -2.2, -2.12, -2.08, -2.05, -2.025, -2.01, -2.0,
                -1.99, -1.975, -1.95, -1.92, -1.88, -1.8, -1.7, -1.6),
    map_temperatures=(0.32, 0.36, 0.40, 0.44, 0.48, 0.50, 0.52, 0.54, 0.56,
                      0.58, 0.60, 0.64, 0.70, 0.80, 0.95),
    map_sampling=SamplingParameters(burn_in=1000, production=2000, sample_every=5),
    critical_sizes=(8, 16, 24),
    critical_temperatures=(0.54, 0.55, 0.555, 0.56, 0.565, 0.57,
                           0.575, 0.58, 0.59, 0.60),
    critical_sampling=SamplingParameters(
        burn_in=3000, production=28000, sample_every=10,
    ),
    histogram_temperatures=(0.44, 0.70),
)

CHEMICAL_SCAN_3D = ChemicalScan(
    dimensions=3,
    map_side=10,
    potentials=(-3.40, -3.30, -3.20, -3.12, -3.06, -3.03, -3.015, -3.0,
                -2.985, -2.97, -2.94, -2.88, -2.80, -2.70, -2.60),
    map_temperatures=(0.72, 0.85, 0.95, 1.00, 1.05, 1.09, 1.12, 1.14, 1.17,
                      1.21, 1.26, 1.35, 1.50),
    map_sampling=SamplingParameters(burn_in=800, production=1800, sample_every=5),
    critical_sizes=(6, 10, 14),
    critical_temperatures=(1.08, 1.10, 1.11, 1.12, 1.125, 1.13, 1.135,
                           1.14, 1.15, 1.17),
    critical_sampling=SamplingParameters(
        burn_in=2500, production=22000, sample_every=10,
    ),
    histogram_temperatures=(0.95, 1.35),
)

# Анимация с переменным числом частиц: строки по T, панели по mu.
CHEMICAL_LIVE_SIDE = 128  # Сторона квадратной решётки, чётная.
CHEMICAL_LIVE_TEMPERATURES = (0.44, 0.70)
CHEMICAL_LIVE_POTENTIALS = (-2.02, -2.0, -1.98)
CHEMICAL_LIVE_SWEEPS_PER_FRAME = 4
CHEMICAL_LIVE_INTERVAL_MS = 60

# Каждый столбец сравнивает один потенциал по разные стороны перехода.
CHEMICAL_LIVE_SIDE_3D = 12  # Чётная сторона куба.
CHEMICAL_LIVE_TEMPERATURES_3D = (0.95, 1.35)
CHEMICAL_LIVE_POTENTIALS_3D = (-3.10, -3.0, -2.90)
CHEMICAL_LIVE_SWEEPS_PER_FRAME_3D = 3
CHEMICAL_LIVE_INTERVAL_MS_3D = 100

# Анимация квадратной решётки.
LIVE_LATTICE = LatticeParameters(side=64, particles=64 * 16)  # Размер и число частиц.
# Каждая температура отображается на отдельной панели.
LIVE_TEMPERATURES = (0.30, 0.42, 0.50, 0.54, 0.57, 0.60, 0.70, 1.00)
LIVE_SWEEPS_PER_FRAME = 1  # Сколько свипов выполнить перед каждым кадром.
LIVE_INTERVAL_MS = 10  # Интервал таймера между кадрами в миллисекундах.

# Те же настройки для анимации кубической решётки.
LIVE_LATTICE_3D = LatticeParameters(side=14, particles=14**3 // 2, dimensions=3)
LIVE_TEMPERATURES_3D = (0.72, 1.13, 1.50)
LIVE_SWEEPS_PER_FRAME_3D = 4
LIVE_INTERVAL_MS_3D = 100

FIGURE_DPI = 180  # Разрешение сохранённых PNG в точках на дюйм.
