"""Проверки канонических средних и обработки измерений."""

from dataclasses import replace
from math import exp
import unittest

import numpy as np

from gas_condensation.config import (
    DEFAULT_SCAN, SCAN_3D, LatticeParameters, SamplingParameters,
)
from gas_condensation.experiment import (
    ChainSettings,
    density_mode,
    downward_crossing,
    run_chain,
    run_experiments,
)
from gas_condensation.theory import exact_moments, hot_energy_per_site


class ExperimentTests(unittest.TestCase):
    def test_exact_two_particles(self) -> None:
        lattice = LatticeParameters(3, 2)
        temperature = 0.6
        # Из 36 равновероятных пар 18 являются ближайшими соседями.
        probability = 1 / (1 + exp(-1 / temperature))
        result = exact_moments(lattice, temperature)
        self.assertAlmostEqual(result.energy_per_site, -probability / 9)
        self.assertAlmostEqual(result.heat_capacity_per_site,
                               probability * (1 - probability) / (9 * temperature**2))
        self.assertAlmostEqual(exact_moments(lattice, 1e12).energy_per_site,
                               hot_energy_per_site(lattice), places=11)
        self.assertEqual(exact_moments(lattice, 1e-310).heat_capacity_per_site, 0)

    def test_exact_two_particles_in_cube(self) -> None:
        lattice = LatticeParameters(3, 2, dimensions=3)
        temperature = 1.13
        # Из 351 пары 81 связывает соседние ячейки.
        probability = 81 / (81 + 270 * exp(-1 / temperature))
        result = exact_moments(lattice, temperature)
        self.assertAlmostEqual(result.energy_per_site, -probability / 27)
        self.assertAlmostEqual(result.heat_capacity_per_site,
                               probability * (1 - probability) / (27 * temperature**2))

    def test_chain_agrees_with_enumeration(self) -> None:
        lattice = LatticeParameters(3, 4)
        sampling = SamplingParameters(100, 3000, 3)
        chain = run_chain(ChainSettings(lattice, 0.55, sampling, 9))
        expected = exact_moments(lattice, 0.55)
        self.assertAlmostEqual(chain.energy_per_site, expected.energy_per_site,
                               delta=0.012)
        self.assertAlmostEqual(chain.heat_capacity, expected.heat_capacity_per_site,
                               delta=0.025)

    def test_density_mode_ignores_translation_and_orientation(self) -> None:
        for dimensions in (2, 3):
            state = np.zeros((8,) * dimensions, dtype=np.uint8)
            state[:4] = 1
            wave = np.exp(2j * np.pi * np.arange(8) / 8)
            expected = density_mode(state, wave)
            self.assertGreater(expected, 0.09)
            translated = np.roll(state.swapaxes(0, -1), 3, axis=-1)
            self.assertAlmostEqual(expected, density_mode(translated, wave))

    def test_sample_steps_after_relaxation(self) -> None:
        chain = run_chain(ChainSettings(LatticeParameters(4, 8), 0.6,
                                        SamplingParameters(12, 21, 5), 57))
        self.assertEqual(chain.sweeps.tolist(), [0, 5, 10, 12, 17, 22, 27, 32, 33])
        self.assertEqual(chain.sweeps[chain.production_mask].tolist(),
                         [17, 22, 27, 32, 33])

    def test_crossing_interpolation(self) -> None:
        temperatures = np.array([0.52, 0.54, 0.56, 0.6])
        crossing = downward_crossing(temperatures, np.array([3, 2, 1, -3]))
        assert crossing is not None
        self.assertAlmostEqual(crossing, 0.57)
        self.assertIsNone(downward_crossing(temperatures, np.array([-3, -2, -1, 1])))

    def test_parallel_runs_reproduce_serial_results(self) -> None:
        scan = replace(DEFAULT_SCAN, sizes=(4, 6), temperatures=(0.50, 0.55, 0.60),
                       sampling=SamplingParameters(5, 10, 2), random_runs=2,
                       stripe_runs=1, workers=1, snapshot_temperatures=(),
                       convergence_temperatures=(), bootstrap_samples=12)
        serial = run_experiments(scan)
        parallel = run_experiments(replace(scan, workers=2))
        for key in serial.points:
            np.testing.assert_array_equal(serial.points[key].chains[0].energy,
                                          parallel.points[key].chains[0].energy)

    def test_cube_scan_uses_half_of_the_volume(self) -> None:
        scan = replace(SCAN_3D, sizes=(4, 6), temperatures=(1.00, 1.13, 1.25),
                       sampling=SamplingParameters(5, 10, 2), random_runs=2,
                       workers=1, snapshot_temperatures=(), convergence_temperatures=(),
                       bootstrap_samples=12)
        results = run_experiments(scan)
        point = results.points[6, 1.13]
        self.assertEqual(point.lattice.particles, 108)
        self.assertEqual(point.chains[0].last_state.shape, (6, 6, 6))
        self.assertEqual(int(point.chains[0].last_state.sum()), 108)
