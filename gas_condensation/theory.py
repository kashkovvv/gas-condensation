"""Аналитические ориентиры и точное решение малой решётки."""

from itertools import combinations
from math import comb, log, sqrt

import numpy as np

from .config import LatticeParameters, check_temperature
from .lattice import count_energy, neighbor_table, state_from_sites

ISING_TEMPERATURE = 1.0 / (2.0 * log(1.0 + sqrt(2.0)))
# Численное значение J/T_c для кубической модели Изинга, J = 1/4 для нашего газа.
# Ferrenberg, Xu, Landau, Phys. Rev. E 97, 043301 (2018).
ISING_TEMPERATURE_3D = 1.0 / (4.0 * 0.221654626)


def density_scale_exponent(dimensions: int) -> float:
    """Степень M в графике для поиска температуры перехода."""
    # В трёх измерениях 1 + eta, eta = 0.03627 (Hasenbusch, PRB 82, 174433).
    return 0.25 if dimensions == 2 else 1.03627


def hot_energy_per_site(parameters: LatticeParameters) -> float:
    """Предел при бесконечной T, когда N ячеек выбираются без возвращения."""
    sites, particles = parameters.sites, parameters.particles
    return -parameters.dimensions * particles * (particles - 1) / (sites * (sites - 1))


def stripe_energy_per_site(side: int, dimensions: int = 2) -> float:
    """Энергия полосы или слоя, занимающего половину ячеек."""
    if side < 4 or side % 2:
        raise ValueError("Формула относится к чётной решётке M >= 4")
    return -dimensions / 2.0 + 1.0 / side


def exact_energy_per_site(parameters: LatticeParameters, temperature: float) -> float:
    """Найти равновесную энергию на ячейку полным перебором конфигураций."""
    check_temperature(temperature)
    sites, particles = parameters.sites, parameters.particles
    states = comb(sites, particles)
    if states > 100_000:
        raise ValueError("Для полного перебора допустимо до 100 000 конфигураций")
    neighbors = neighbor_table(parameters.side, parameters.dimensions)
    energy = np.fromiter(
        (count_energy(state_from_sites(sites, selected), neighbors)
         for selected in combinations(range(sites), particles)),
        dtype=float, count=states,
    )
    minimum = float(energy.min())
    if temperature == 0:
        return minimum / sites
    # Вычитаем минимум до экспоненты для устойчивости при малой температуре.
    offset = energy - minimum
    with np.errstate(over="ignore", under="ignore"):
        weight = np.exp(-offset / temperature)
    weight /= weight.sum()
    mean_offset = float(np.dot(weight, offset))
    return (minimum + mean_offset) / sites
