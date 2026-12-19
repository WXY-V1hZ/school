import unittest
from experiments.exp2.experiment import worker, fixture
from experiments.exp3.experiment import prompt
from experiments.exp3.probes import REFERENCES, compare, probe


class TestNovelty(unittest.TestCase):
    def test_baseline_and_renaming(self):
        refs = {f.__name__: probe(f) for f in REFERENCES}
        source = fixture("mutate", 0).replace("start", "left")
        result = worker("mutate", source, probe=True)
        self.assertEqual(compare(result, refs)["exact"], "invert")
        self.assertEqual(compare(result, refs)["distance"], 0)

    def test_invalid(self):
        self.assertIn("error", worker("mutate", fixture("mutate", 2), probe=True))

    def test_controls(self):
        self.assertIn("旅行商", prompt("open", 0))
        self.assertNotIn("旅行商", prompt("masked", 0))
        self.assertTrue(prompt("restricted", 0).startswith(prompt("masked", 0)))
        self.assertEqual(len({prompt("constructive", i) for i in range(8)}), 4)


class TestScheduler(unittest.TestCase):
    def test_formal_concurrency_freeze_and_resume(self):
        import json
        from pathlib import Path
        from threading import Barrier
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from experiments.exp3.experiment import Study, DEFAULT_API_JOBS

        gate = Barrier(96, timeout=15)

        def reply(*args):
            gate.wait()
            return {"raw": "offline"}

        with TemporaryDirectory() as folder:
            root = Path(folder)

            class Offline(Study):
                def log(self, text):
                    pass

                def propose(self, line, number, raw):
                    return dict(score=number, number=number, digest=str(number), source=raw)

                def runs(inner, stage, candidate=None):
                    if stage == "test":
                        self.assertTrue((root / "frozen.json").exists())
                    return [{"gap": 1}]

            study = Offline(root, None, jobs=2)
            result = probe(REFERENCES[0])
            with patch("experiments.exp3.experiment.generate", side_effect=reply) as generate, \
                 patch("experiments.exp3.experiment.worker", return_value=result):
                study.run_study(3, 8, DEFAULT_API_JOBS)
                self.assertEqual(generate.call_count, 96)
                generate.side_effect = AssertionError("unexpected API call")
                study.run_study(3, 8, 1)
            self.assertEqual(len(json.loads((root / "summary.json").read_text())), 12)
            self.assertEqual(len(study.evaluations), 3)
