"""Аналитические ориентиры и точное решение малой решётки."""

from dataclasses import dataclass
from itertools import combinations
from math import comb, log, sqrt

import numpy as np

from .config import LatticeParameters, check_temperature
from .lattice import count_energy, neighbor_table, state_from_sites

ISING_TEMPERATURE = 1.0 / (2.0 * log(1.0 + sqrt(2.0)))


def hot_energy_per_site(parameters: LatticeParameters) -> float:
    """Предел при бесконечной T, когда N ячеек выбираются без возвращения."""
    return -2.0 * parameters.particles * (parameters.particles - 1) / (
        parameters.sites * (parameters.sites - 1)
    )


def stripe_energy_per_site(side: int) -> float:
    """Энергия основного состояния при чётном M и N = M^2/2."""
    if side < 4 or side % 2:
        raise ValueError("Формула относится к чётной решётке M >= 4")
    return -1.0 + 1.0 / side


@dataclass(frozen=True)
class ExactMoments:
    energy_per_site: float
    heat_capacity_per_site: float


def exact_moments(parameters: LatticeParameters, temperature: float) -> ExactMoments:
    """Вычислить канонические моменты полным перебором небольшой системы."""
    check_temperature(temperature)
    sites, particles = parameters.sites, parameters.particles
    states = comb(sites, particles)
    if states > 100_000:
        raise ValueError("Для полного перебора допустимо до 100 000 конфигураций")
    neighbors = neighbor_table(parameters.side)
    energy = np.fromiter(
        (count_energy(state_from_sites(sites, selected), neighbors)
         for selected in combinations(range(sites), particles)),
        dtype=float, count=states,
    )
    minimum = float(energy.min())
    if temperature == 0:
        return ExactMoments(minimum / sites, 0.0)
    # Вычитаем минимум до экспоненты для устойчивости при малой температуре.
    offset = energy - minimum
    with np.errstate(over="ignore", under="ignore"):
        weight = np.exp(-offset / temperature)
    weight /= weight.sum()
    mean_offset = float(np.dot(weight, offset))
    scaled_delta = (offset[weight > 0] - mean_offset) / temperature
    capacity = float(np.dot(weight[weight > 0], scaled_delta**2)) / sites
    return ExactMoments((minimum + mean_offset) / sites, capacity)
