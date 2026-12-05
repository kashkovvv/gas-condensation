"""Проверки обменов, сохранения N и периодических границ."""

import unittest
from random import Random

import numpy as np

from gas_condensation.config import LatticeParameters
from gas_condensation.lattice import (
    LatticeGas, count_energy, exchange_energy, neighbor_table,
)
from gas_condensation.theory import stripe_energy_per_site


class LatticeTests(unittest.TestCase):
    def test_wrap_and_single_count(self) -> None:
        gas = LatticeGas(LatticeParameters(4, 2), 0.6, 9)
        state = [int(index in (0, 3)) for index in range(16)]
        self.assertEqual(count_energy(state, gas.neighbors), -1)

    def test_cube_wraps_in_depth(self) -> None:
        neighbors = neighbor_table(3, dimensions=3)
        self.assertEqual(neighbors[0], (2, 1, 6, 3, 18, 9))
        state = [int(index in (0, 18)) for index in range(27)]
        self.assertEqual(count_energy(state, neighbors), -1)
        self.assertEqual(exchange_energy(state, neighbors, 0, 9), 0)

    def test_cube_preserves_particles_and_counts_energy(self) -> None:
        for temperature in (0, 1.13):
            lattice = LatticeParameters(6, 108, dimensions=3)
            gas = LatticeGas(lattice, temperature, 128)
            initial_energy = gas.energy
            gas.advance(40)
            state = gas.snapshot()
            self.assertEqual(state.shape, (6, 6, 6))
            self.assertEqual(int(state.sum()), lattice.particles)
            pairs = sum(int((state * np.roll(state, 1, axis=axis)).sum())
                        for axis in range(3))
            self.assertEqual(gas.energy, -pairs)
            if temperature == 0:
                self.assertLessEqual(gas.energy, initial_energy)

    def test_local_delta_matches_full_recount_for_all_exchanges(self) -> None:
        rng = Random(21)
        for side in (3, 4, 7):
            sites = side**2
            neighbors = neighbor_table(side)
            for particles in (1, sites // 2, sites - 1):
                occupied = rng.sample(range(sites), particles)
                state = [int(index in occupied) for index in range(sites)]
                energy = count_energy(state, neighbors)
                vacant = [index for index in range(sites) if not state[index]]
                for source in occupied:
                    for target in vacant:
                        delta = exchange_energy(state, neighbors, source, target)
                        state[source], state[target] = 0, 1
                        self.assertEqual(delta, count_energy(state, neighbors) - energy)
                        state[source], state[target] = 1, 0

    def test_advance_preserves_particles_and_energy_accounting(self) -> None:
        for temperature in (0, 0.36, 1, 100):
            for particles in (1, 19, 35):
                gas = LatticeGas(LatticeParameters(6, particles), temperature, 128)
                old_energy = gas.energy
                gas.advance(70)
                self.assertEqual(int(gas.snapshot().sum()), particles)
                self.assertEqual(gas.energy, count_energy(gas.state, gas.neighbors))
                self.assertEqual(len(set(gas.occupied + gas.vacant)), 36)
                self.assertEqual(gas.attempts, 70 * 36)
                if temperature == 0:
                    self.assertLessEqual(gas.energy, old_energy)

    def test_stripe_ground_state(self) -> None:
        for side in (4, 8, 12):
            gas = LatticeGas(LatticeParameters(side, side**2 // 2), 0.0, 1, stripe=True)
            self.assertAlmostEqual(gas.energy / side**2, stripe_energy_per_site(side))

    def test_bad_parameters(self) -> None:
        for side, particles in ((2, 1), (4, 0), (4, 16)):
            with self.assertRaises(ValueError):
                LatticeParameters(side, particles)
        with self.assertRaises(ValueError):
            LatticeGas(LatticeParameters(4, 4), float("nan"), 1)
