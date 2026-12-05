"""Обмен занятых и пустых ячеек по алгоритму Метрополиса."""

from math import exp
from random import Random

import numpy as np
from numpy.typing import NDArray

from .config import LatticeParameters, check_temperature

Neighbors = tuple[int, int, int, int]


def neighbor_table(side: int) -> list[Neighbors]:
    """Четыре соседа каждой ячейки, с переходом через границу."""
    return [
        (row * side + (col - 1) % side, row * side + (col + 1) % side,
         ((row - 1) % side) * side + col, ((row + 1) % side) * side + col)
        for row in range(side) for col in range(side)
    ]


def count_energy(state: list[int], neighbors: list[Neighbors]) -> int:
    """Энергия в единицах связи: каждое ребро считается один раз."""
    return -sum(
        state[index] * (state[adjacent[1]] + state[adjacent[3]])
        for index, adjacent in enumerate(neighbors)
    )


def exchange_energy(
    state: list[int], neighbors: list[Neighbors], source: int, target: int,
) -> int:
    """Изменение энергии при переносе из занятой ячейки в пустую."""
    left, right, up, down = neighbors[source]
    removed = state[left] + state[right] + state[up] + state[down]
    left, right, up, down = neighbors[target]
    added = state[left] + state[right] + state[up] + state[down]
    # Если ячейки смежные, исходная частица уже исчезла перед образованием связей.
    return removed - added + (source in neighbors[target])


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
        self.neighbors = neighbor_table(parameters.side)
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
            for delta in range(1, 5)
        )

    def advance(self, sweeps: int) -> None:
        """Выполнить M^2 случайных попыток обмена за каждый свип."""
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
        side = self.parameters.side
        return np.asarray(self.state, dtype=np.uint8).reshape((side, side))


def state_from_sites(sites: int, occupied: tuple[int, ...]) -> list[int]:
    """Конфигурация для полного перебора малой решётки."""
    state = [0] * sites
    for index in occupied:
        state[index] = 1
    return state
