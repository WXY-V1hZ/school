import itertools
import math
import random
import unittest

from tsp_ga import CITIES, Config, distance_matrix, exact_length, pmx, solve
from tsp_ga import swap_mutation, tour_length


class GeneticAlgorithmTests(unittest.TestCase):
    def test_pmx_mapping_and_parent_preservation(self):
        first, second = [0, 1, 2, 3, 4, 5], [5, 3, 1, 4, 0, 2]
        children = pmx(first, second, 1, 4)
        self.assertEqual(children, ([5, 1, 2, 3, 0, 4], [0, 3, 1, 4, 2, 5]))
        self.assertEqual(first, [0, 1, 2, 3, 4, 5])
        self.assertEqual(second, [5, 3, 1, 4, 0, 2])

    def test_pmx_randomized_permutation_invariants(self):
        rng = random.Random(123)
        for n in (2, 3, 10, 30):
            for _ in range(200):
                a, b = rng.sample(range(n), n), rng.sample(range(n), n)
                left, right = sorted(rng.sample(range(n + 1), 2))
                first, second = pmx(a, b, left, right)
                self.assertEqual(sorted(first), list(range(n)))
                self.assertEqual(sorted(second), list(range(n)))
                self.assertEqual(first[left:right], a[left:right])
                self.assertEqual(second[left:right], b[left:right])

    def test_swap_probability_and_permutation(self):
        original = list(range(10))
        route = original.copy()
        swap_mutation(route, 0, random.Random(42))
        self.assertEqual(route, original)
        swap_mutation(route, 1, random.Random(42))
        self.assertEqual(sorted(route), original)
        self.assertEqual(sum(a != b for a, b in zip(route, original)), 2)

    def test_closed_tour_and_distance_rounding(self):
        points = [(0, 0), (3, 0), (3, 4)]
        self.assertEqual(tour_length([0, 1, 2], distance_matrix(points)), 12)
        distances = distance_matrix([(0, 0), (1, 1)], "tsplib")
        self.assertEqual(distances, [[0, 1], [1, 0]])

    def test_exact_solver_matches_brute_force(self):
        points = CITIES[:7]
        distances = distance_matrix(points)
        brute_force = min(tour_length([0, *tail], distances)
                          for tail in itertools.permutations(range(1, len(points))))
        self.assertAlmostEqual(exact_length(points), brute_force)

    def test_ga_reproducibility_elitism_and_valid_route(self):
        config = Config(population=21, generations=30)
        first, second = solve(10, 0.1, 42, config), solve(10, 0.1, 42, config)
        self.assertEqual(first.route, second.route)
        self.assertEqual(first.best_history, second.best_history)
        self.assertEqual(sorted(first.route), list(range(10)))
        self.assertEqual(first.route[0], 0)
        self.assertEqual(len(first.best_history), config.generations + 1)
        self.assertTrue(all(a >= b for a, b in zip(
            first.best_history, first.best_history[1:])))
        self.assertAlmostEqual(first.best_length,
                               tour_length(first.route, distance_matrix(CITIES[:10])))
        self.assertGreaterEqual(first.best_length + 1e-8, exact_length(CITIES[:10]))
        self.assertTrue(all(math.isfinite(x) for x in first.best_history))

    def test_no_variation_preserves_initial_best(self):
        run = solve(10, 0, 2, Config(population=15, generations=10, crossover=0))
        self.assertEqual(len(set(run.best_history)), 1)


if __name__ == "__main__":
    unittest.main()
