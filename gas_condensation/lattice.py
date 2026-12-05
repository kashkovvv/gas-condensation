"""Обмен занятых и пустых ячеек по алгоритму Метрополиса."""

from math import exp
from random import Random

import numpy as np
from numpy.typing import NDArray

from .config import LatticeParameters, check_temperature

Neighbors = tuple[int, ...]


def neighbor_table(side: int, dimensions: int = 2) -> list[Neighbors]:
    """По два соседа на каждой оси, с переходом через край решётки."""
    strides = tuple(side**axis for axis in range(dimensions))
    neighbors = []
    for site in range(side**dimensions):
        adjacent = []
        for stride in strides:
            coordinate = site // stride % side
            start = site - coordinate * stride
            adjacent.append(start + (coordinate - 1) % side * stride)
            adjacent.append(start + (coordinate + 1) % side * stride)
        neighbors.append(tuple(adjacent))
    return neighbors


def count_energy(state: list[int], neighbors: list[Neighbors]) -> int:
    """Энергия в единицах связи: каждое ребро считается один раз."""
    return -sum(
        sum(state[other] for other in adjacent[1::2])
        for index, adjacent in enumerate(neighbors)
        if state[index]
    )


def exchange_energy(
    state: list[int], neighbors: list[Neighbors], source: int, target: int,
) -> int:
    """Изменение энергии при переносе из занятой ячейки в пустую."""
    source_neighbors = neighbors[source]
    target_neighbors = neighbors[target]
    removed = (state[source_neighbors[0]] + state[source_neighbors[1]]
               + state[source_neighbors[2]] + state[source_neighbors[3]])
    added = (state[target_neighbors[0]] + state[target_neighbors[1]]
             + state[target_neighbors[2]] + state[target_neighbors[3]])
    if len(source_neighbors) == 6:
        removed += state[source_neighbors[4]] + state[source_neighbors[5]]
        added += state[target_neighbors[4]] + state[target_neighbors[5]]
    # Если ячейки смежные, исходная частица уже исчезла перед образованием связей.
    return removed - added + (source in target_neighbors)


class LatticeGas:
    """Состояние решёточного газа и одна цепь Монте-Карло."""

    def __init__(
        self, parameters: LatticeParameters, temperature: float, seed: int,
        *, stripe: bool = False,
    ) -> None:
        check_temperature(temperature)
        self.parameters = parameters
        self.temperature = temperature
        self.random = Random(seed)
        self.neighbors = neighbor_table(parameters.side, parameters.dimensions)
        sites = range(parameters.sites)
        self.occupied = (list(range(parameters.particles)) if stripe
                         else self.random.sample(sites, parameters.particles))
        occupied_set = set(self.occupied)
        self.vacant = [site for site in sites if site not in occupied_set]
        self.state = [int(site in occupied_set) for site in sites]
        self.energy = count_energy(self.state, self.neighbors)
        self.attempts = 0
        self.accepted = 0
        self.boltzmann = (1.0,) + tuple(
            exp(-delta / temperature) if temperature > 0 else 0.0
            for delta in range(1, 2 * parameters.dimensions + 1)
        )

    def advance(self, sweeps: int) -> None:
        """На каждый свип сделать столько попыток, сколько ячеек в решётке."""
        if sweeps < 0:
            raise ValueError("Число свипов должно быть неотрицательным")
        occupied, vacant, state = self.occupied, self.vacant, self.state
        neighbors, boltzmann = self.neighbors, self.boltzmann
        random, randrange = self.random.random, self.random.randrange
        particles, holes = len(occupied), len(vacant)
        energy, accepted = self.energy, self.accepted
        attempts = sweeps * self.parameters.sites
        for _ in range(attempts):
            first, second = randrange(particles), randrange(holes)
            source, target = occupied[first], vacant[second]
            delta = exchange_energy(state, neighbors, source, target)
            if delta <= 0 or random() < boltzmann[delta]:
                state[source], state[target] = 0, 1
                occupied[first], vacant[second] = target, source
                energy += delta
                accepted += 1
        self.energy, self.accepted = energy, accepted
        self.attempts += attempts

    def snapshot(self) -> NDArray[np.uint8]:
        """Независимая копия решётки для измерений и рисунков."""
        return np.asarray(self.state, dtype=np.uint8).reshape(self.parameters.shape)


def state_from_sites(sites: int, occupied: tuple[int, ...]) -> list[int]:
    """Конфигурация для полного перебора малой решётки."""
    state = [0] * sites
    for index in occupied:
        state[index] = 1
    return state
