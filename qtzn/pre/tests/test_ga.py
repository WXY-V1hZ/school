import unittest
from random import Random

from ga.core import Action, Operators, run
from ga.tsp import TSP, baseline


class FrameworkTests(unittest.TestCase):
    def test_closed_tour_and_symmetry(self):
        square = TSP([(0, 0), (1, 0), (1, 1), (0, 1)])
        tour = (0, 1, 2, 3)
        self.assertEqual(square.evaluate(tour), 4)
        self.assertEqual(square.diversity([tour, tour[::-1], (1, 2, 3, 0)]), 0)
        self.assertEqual(square.diversity([tour, (0, 2, 1, 3)]), 0.5)
        with self.assertRaises(ValueError):
            square.evaluate((0, 1, 1, 3))

    def test_reproducible_search(self):
        rng = Random(7)
        problem = TSP([(rng.random(), rng.random()) for _ in range(20)])

        def search():
            return list(run(problem, baseline, lambda s: Action(1, 1),
                            size=20, generations=30))

        steps = search()
        self.assertEqual(steps, search())
        scores = [step.state.best for step in steps]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for step in steps:
            self.assertEqual(problem.evaluate(step.solution), step.state.best)

    def test_custom_problem_and_fixed_interval(self):
        class Countdown:
            def sample(self, rng):
                return 10

            def evaluate(self, x):
                return x

            def diversity(self, population):
                return 0.0

        def control(state):
            return Action(0, int(state.generation > 0))

        ops = Operators(lambda a, b, rng: a, lambda x, rng: x - 1)
        steps = list(run(Countdown(), ops, control, size=2, generations=6, interval=2))
        self.assertEqual([s.state.generation for s in steps if s.decision], [0, 2, 4])
        self.assertEqual(steps[2].state.stagnation, 2)
        self.assertEqual(steps[-1].solution, 6)

    def test_adaptive_threshold(self):
        from ga.control import adaptive
        from ga.core import State

        for stall, rate in [(9, 0.2), (10, 0.3), (480, 0.3), (0, 0.2)]:
            action = adaptive(State(480, 9119, 500, 550, 0.3, stall))
            self.assertEqual((action.crossover_rate, action.mutation_rate), (0.9, rate))

    def test_invalid_action(self):
        for args in [(1.1, 0), (0, -1), (0, 0, 1.5)]:
            with self.assertRaises(ValueError):
                Action(*args)

    def test_tool_feedback_and_duration(self):
        from ga.control import LLMController
        import json

        import httpx
        from openai import OpenAI

        def chat(req):
            request = json.loads(req.content)
            self.assertEqual(request["reasoning_effort"], effort)
            messages = request["messages"]
            fields = request["tools"][0]["function"]["parameters"]["properties"]
            self.assertEqual(set(fields), {"crossover_rate", "mutation_rate", "reason", "strategy"})
            args = dict(crossover_rate=0.9, mutation_rate=0.2, reason="test", strategy="maintain")
            if len(messages) > 2:
                self.assertEqual(messages[-1]["role"], "tool")
                self.assertEqual(messages[-2]["reasoning_content"], "mock")
                self.assertEqual(messages[-1]["tool_call_id"], messages[-2]["tool_calls"][0]["id"])
                self.assertEqual(json.loads(messages[-1]["content"])["duration"], 1)
            call = {"id": str(len(messages)), "type": "function", "function": {
                "name": "adjust_parameters", "arguments": json.dumps(args),
            }}
            return httpx.Response(200, json={
                "choices": [{"message": {"role": "assistant", "reasoning_content": "mock", "tool_calls": [call]}}],
                "usage": {"total_tokens": 42},
            })

        client = OpenAI(api_key="mock", http_client=httpx.Client(transport=httpx.MockTransport(chat)))
        self.addCleanup(client.close)

        problem = TSP([(0, 0), (1, 0), (0, 1)])

        for effort in ("none", "low", "high", "max"):
            with self.subTest(effort=effort):
                control = LLMController("mock", "TSP", interval=3, client=client, effort=effort)
                steps = run(problem, baseline, control, generations=4, size=4, interval=3)
                self.assertEqual([s.state.generation for s in steps if s.decision], [0, 3])
                self.assertEqual(control.last_usage["total_tokens"], 42)

        with self.assertRaises(ValueError):
            LLMController("mock", "TSP", interval=3, client=client, effort="medium")

    def test_tool_constraints(self):
        from ga.control import Parameters

        valid = dict(crossover_rate=1, mutation_rate=0.2, reason="test", strategy="maintain")
        with self.assertRaises(ValueError):
            Parameters(**valid, next_wakeup=1)
        for override in [
            {"mutation_rate": "0.2"}, {"crossover_rate": True},
            {"strategy": "invalid"}, {"reason": None}, {"unknown": 1},
        ]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                Parameters(**(valid | override))

    def test_tsplib(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = Path(directory) / "triangle.tsp"
            path.write_text("TYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EUC_2D\n"
                            "NODE_COORD_SECTION\n3 0 1\n1 0 0\n2 2.5 0\nEOF\n")
            tsp = TSP.from_tsplib(path)
            self.assertEqual(tsp.distances[0][1], 3)
            self.assertEqual(tsp.evaluate((0, 1, 2)), 7)
            path.write_text(path.read_text().replace("EUC_2D", "GEO"))
            with self.assertRaises(ValueError):
                TSP.from_tsplib(path)

    def test_bundled_optima(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from ga.tsp import known_optimum

        data = Path(__file__).resolve().parents[1] / "data"
        instances = list(data.glob("*.tsp"))
        self.assertEqual(len(instances), 14)
        for path in instances:
            with self.subTest(instance=path.name):
                TSP.from_tsplib(path)
                self.assertGreater(known_optimum(path), 0)
        self.assertEqual(known_optimum(data / "berlin52.tsp"), 7542)
        with TemporaryDirectory() as directory:
            copy = Path(directory) / "berlin52.tsp"
            copy.write_bytes((data / "eil51.tsp").read_bytes())
            self.assertIsNone(known_optimum(copy))

    def test_period_feedback(self):
        from ga.control import observation
        from ga.core import State

        start = State(0, 500, 100, 120, 0.75, 0)
        end = State(480, 20, 90, 96, 0.5, 17, 0.1, 3)
        self.assertNotIn("best_improvement", observation(start, None, 480))
        feedback = observation(end, start, 480)
        self.assertEqual(feedback["duration"], 20)
        self.assertEqual(feedback["progress"], 0.96)
        self.assertEqual(feedback["best_improvement"], 0.1)
        self.assertEqual(feedback["mean_improvement"], 0.2)
        self.assertEqual(feedback["diversity_change"], -0.25)
        self.assertEqual(feedback["improvement_count"], 3)
