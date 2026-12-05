"""Независимые прогоны, равновесные средние и оценка перехода."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import NDArray

from .config import (
    CHECK_LATTICE,
    CHECK_RUNS,
    CHECK_SAMPLING,
    CHECK_TEMPERATURES,
    DEFAULT_SCAN,
    LatticeParameters,
    SamplingParameters,
    ScanParameters,
)
from .lattice import LatticeGas
from .theory import ExactMoments, density_scale_exponent, exact_moments

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def density_mode(state: NDArray[np.uint8], wave: NDArray[np.complex128]) -> float:
    """Сумма квадратов первых Фурье-мод по осям, делённая на квадрат числа ячеек."""
    axes = tuple(range(state.ndim))
    power = 0.0
    for axis in axes:
        other_axes = tuple(other for other in axes if other != axis)
        amplitude = np.dot(state.sum(axis=other_axes), wave)
        power += float(abs(amplitude)**2)
    return power / state.size**2


@dataclass(frozen=True)
class ChainSettings:
    lattice: LatticeParameters
    temperature: float
    sampling: SamplingParameters
    seed: int
    stripe: bool = False


@dataclass(frozen=True)
class ChainResult:
    settings: ChainSettings
    sweeps: IntArray
    energy: FloatArray
    mode: FloatArray
    last_state: NDArray[np.uint8]

    @property
    def production_mask(self) -> NDArray[np.bool_]:
        return self.sweeps > self.settings.sampling.burn_in

    @property
    def energy_per_site(self) -> float:
        mean = float(self.energy[self.production_mask].mean())
        return mean / self.settings.lattice.sites

    @property
    def heat_capacity(self) -> float:
        temperature = self.settings.temperature
        if temperature == 0:
            return float("nan")
        energy = self.energy[self.production_mask]
        centered = (energy - energy.mean()) / temperature
        return float(np.mean(centered**2)) / self.settings.lattice.sites

    @property
    def mean_mode(self) -> float:
        return float(self.mode[self.production_mask].mean())


def run_chain(settings: ChainSettings) -> ChainResult:
    """Записать релаксацию и измерения после неё."""
    gas = LatticeGas(settings.lattice, settings.temperature, settings.seed,
                     stripe=settings.stripe)
    sampling = settings.sampling
    sweeps = np.concatenate((
        np.arange(0, sampling.burn_in, sampling.sample_every, dtype=np.int64),
        sampling.burn_in + np.arange(
            0, sampling.production + 1, sampling.sample_every, dtype=np.int64),
    ))
    if sweeps[-1] != sampling.burn_in + sampling.production:
        sweeps = np.append(sweeps, sampling.burn_in + sampling.production)
    energy = np.empty(len(sweeps))
    mode = np.empty(len(sweeps))
    side = settings.lattice.side
    wave = np.exp(2j * np.pi * np.arange(side) / side)
    previous = 0
    for index, sweep in enumerate(sweeps):
        gas.advance(int(sweep) - previous)
        previous = int(sweep)
        energy[index] = gas.energy
        mode[index] = density_mode(gas.snapshot(), wave)
    return ChainResult(settings, sweeps, energy, mode, gas.snapshot())


@dataclass(frozen=True)
class Estimate:
    mean: float
    stderr: float


def estimate(values: list[float]) -> Estimate:
    """Среднее и стандартная ошибка по независимым прогонам."""
    stderr = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    return Estimate(float(np.mean(values)), stderr)


@dataclass(frozen=True)
class TemperaturePoint:
    lattice: LatticeParameters
    temperature: float
    chains: tuple[ChainResult, ...]

    @property
    def energy(self) -> Estimate:
        return estimate([chain.energy_per_site for chain in self.chains])

    @property
    def heat_capacity(self) -> Estimate:
        return estimate([chain.heat_capacity for chain in self.chains])

    @property
    def scaled_mode(self) -> Estimate:
        factor = self.lattice.side**density_scale_exponent(self.lattice.dimensions)
        return estimate([chain.mean_mode * factor for chain in self.chains])


@dataclass(frozen=True)
class Crossing:
    sizes: tuple[int, int]
    temperature: float
    lower: float
    upper: float
    bootstrap_fraction: float


@dataclass(frozen=True)
class ExperimentResults:
    parameters: ScanParameters
    points: dict[tuple[int, float], TemperaturePoint]
    crossings: tuple[Crossing, ...]

    def curve(self, side: int) -> list[TemperaturePoint]:
        return [self.points[side, temperature]
                for temperature in self.parameters.temperatures]


@dataclass(frozen=True)
class ValidationPoint:
    temperature: float
    exact: ExactMoments
    energy: Estimate
    heat_capacity: Estimate


def downward_crossing(temperatures: FloatArray, difference: FloatArray) -> float | None:
    """Интерполировать самое крутое пересечение нуля сверху вниз."""
    candidates = np.flatnonzero((difference[:-1] > 0) & (difference[1:] <= 0))
    if not candidates.size:
        return None
    slopes = np.diff(difference)[candidates] / np.diff(temperatures)[candidates]
    index = candidates[np.argmin(slopes)]
    return float(temperatures[index] - difference[index] / slopes.min())


def find_crossing(
    small: list[TemperaturePoint], large: list[TemperaturePoint],
    parameters: ScanParameters, rng: np.random.Generator,
) -> Crossing | None:
    low, high = parameters.crossing_window
    pairs = [(first, second) for first, second in zip(small, large, strict=True)
             if low <= first.temperature <= high]
    temperatures = np.asarray([first.temperature for first, _ in pairs])
    exponent = density_scale_exponent(parameters.dimensions)

    def mode_samples(points: list[TemperaturePoint]) -> FloatArray:
        return np.asarray([[chain.mean_mode * point.lattice.side**exponent
                            for chain in point.chains] for point in points])

    first = mode_samples([point for point, _ in pairs])
    second = mode_samples([point for _, point in pairs])
    difference = second.mean(axis=1) - first.mean(axis=1)
    temperature = downward_crossing(temperatures, difference)
    if temperature is None:
        return None

    def resample(data: FloatArray) -> FloatArray:
        # Сохраняем число цепей каждого способа инициализации.
        groups = (data[:, :parameters.random_runs], data[:, parameters.random_runs:])
        totals = []
        for group in groups:
            rows, runs = group.shape
            shape = (parameters.bootstrap_samples, rows, runs)
            indices = rng.integers(runs, size=shape)
            totals.append(group[np.arange(rows)[None, :, None], indices].sum(axis=2))
        return np.asarray((totals[0] + totals[1]) / data.shape[1], dtype=float)

    differences = resample(second) - resample(first)
    samples = [crossing for diff in differences
               if (crossing := downward_crossing(temperatures, diff)) is not None]
    lower, upper = np.quantile(samples, (0.16, 0.84)) if samples else (np.nan, np.nan)
    sizes = (small[0].lattice.side, large[0].lattice.side)
    return Crossing(sizes, temperature, float(lower), float(upper),
                    len(samples) / parameters.bootstrap_samples)


def run_experiments(parameters: ScanParameters = DEFAULT_SCAN) -> ExperimentResults:
    """Запустить температурный скан, сохраняя порядок независимо от числа процессов."""
    rng = np.random.default_rng(parameters.seed)
    settings = []
    for side, temperature in product(parameters.sizes, parameters.temperatures):
        lattice = LatticeParameters(side, side**parameters.dimensions // 2,
                                    parameters.dimensions)
        for index in range(parameters.random_runs + parameters.stripe_runs):
            settings.append(ChainSettings(
                lattice, temperature, parameters.sampling, int(rng.integers(2**63)),
                stripe=index >= parameters.random_runs,
            ))
    if parameters.workers == 1:
        runs = list(map(run_chain, settings))
    else:
        with ProcessPoolExecutor(max_workers=parameters.workers) as executor:
            runs = list(executor.map(run_chain, settings))
    groups: dict[tuple[int, float], list[ChainResult]] = {}
    for run in runs:
        key = (run.settings.lattice.side, run.settings.temperature)
        groups.setdefault(key, []).append(run)
    points = {key: TemperaturePoint(group[0].settings.lattice, key[1], tuple(group))
              for key, group in groups.items()}
    curves = [[points[side, temperature] for temperature in parameters.temperatures]
              for side in parameters.sizes]
    crossings = tuple(
        crossing for small, large in zip(curves[:-1], curves[1:], strict=True)
        if (crossing := find_crossing(small, large, parameters, rng)) is not None
    )
    return ExperimentResults(parameters, points, crossings)


def run_validation(
    lattice: LatticeParameters = CHECK_LATTICE,
    temperatures: tuple[float, ...] = CHECK_TEMPERATURES,
) -> tuple[ValidationPoint, ...]:
    """Сравнить среднюю энергию и теплоёмкость с полным перебором."""
    rng = np.random.default_rng(DEFAULT_SCAN.seed)
    results = []
    for temperature in temperatures:
        chains = [
            run_chain(ChainSettings(lattice, temperature, CHECK_SAMPLING,
                                    int(rng.integers(2**63))))
            for _ in range(CHECK_RUNS)
        ]
        point = TemperaturePoint(lattice, temperature, tuple(chains))
        exact = exact_moments(lattice, temperature)
        results.append(ValidationPoint(temperature, exact, point.energy,
                                       point.heat_capacity))
    return tuple(results)
