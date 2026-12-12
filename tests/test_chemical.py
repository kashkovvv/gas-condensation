import unittest
from unittest.mock import patch

import numpy as np

from gas_condensation.chemical import ChemicalGas, binder_cumulants, sample_density
from gas_condensation.config import SamplingParameters


class ChemicalPotentialTests(unittest.TestCase):
    def test_density_matches_enumeration_at_fixed_potential(self) -> None:
        side = 4
        sites = side**2
        bits = (np.arange(2**sites)[:, None] >> np.arange(sites)) & 1
        states = bits.reshape(-1, side, side)
        particles = bits.sum(axis=1)
        neighbors = np.roll(states, 1, axis=1) + np.roll(states, 1, axis=2)
        energy = -np.sum(states * neighbors, axis=(1, 2))
        temperature = 0.8
        potentials = np.array([-2.2, -1.8])
        samples = sample_density(
            side, np.full_like(potentials, temperature), potentials,
            SamplingParameters(burn_in=200, production=4000, sample_every=5), 4, 144,
        )
        observed = samples.mean(axis=(0, 2))
        for potential, mean in zip(potentials, observed, strict=True):
            weight = np.exp(-(energy - potential * particles) / temperature)
            exact = np.average(particles / sites, weights=weight)
            self.assertAlmostEqual(float(mean), float(exact), delta=0.012)
        self.assertGreater(float(observed[1]), float(observed[0]))

    def test_binder_cumulant_for_two_fixed_densities(self) -> None:
        samples = np.array([0.1, 0.9]).reshape(2, 1, 1)
        self.assertAlmostEqual(float(binder_cumulants(samples)[0, 0]), 2 / 3)

    def test_cube_update_counts_all_six_periodic_neighbors(self) -> None:
        gas = ChemicalGas(4, np.array([0.5, 0.5]), np.array([-3.0, -3.0]),
                          runs=1, seed=42, dimensions=3)
        # Два прогона отличаются одним соседом через край по третьей оси.
        gas.state[:, :, [1, 3, 4, 12, 16]] = 1
        gas.state[0, 0, 48] = 1
        # При шести соседях вероятность около 0.998, при пяти около 0.982.
        with patch.object(gas, "rng") as rng:
            rng.random.return_value = np.full(gas.update_shape, 0.99)
            gas.advance(1)
        self.assertEqual(gas.state[:, 0, 0].tolist(), [1, 0])
        self.assertEqual(gas.sweeps, 1)

    def test_cube_equilibrium_is_symmetric_around_minus_three(self) -> None:
        samples = sample_density(
            4, np.array([1.5, 1.5]), np.array([-3.2, -2.8]),
            SamplingParameters(200, 4000, 5), 4, 234, dimensions=3,
        )
        low, high = samples.mean(axis=(0, 2))
        self.assertLess(float(low), 0.45)
        self.assertGreater(float(high), 0.55)
        self.assertAlmostEqual(float(low + high), 1.0, delta=0.02)
