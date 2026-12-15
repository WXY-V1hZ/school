import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import httpx
from openai import APIStatusError, OpenAI

from ga.batch import execute
from ga.graphics import Canvas
from ga.records import Job, gap_at


class RecordTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "run.json"
        self.job = Job("eil51", 0, "LLM", "low", size=4, generations=5, interval=2)

    def test_resume(self):
        requests = []

        def chat(request):
            requests.append(json.loads(request.content)["messages"])
            if len(requests) == 2:
                return httpx.Response(503)
            args = dict(crossover_rate=0.9, mutation_rate=0.2, reason="test", strategy="maintain")
            call = dict(id=str(len(requests)), type="function",
                        function=dict(name="adjust_parameters", arguments=json.dumps(args)))
            message = dict(role="assistant", tool_calls=[call], reasoning_content="private")
            return httpx.Response(200, json=dict(choices=[dict(message=message)], usage=dict(
                prompt_tokens=6, completion_tokens=4, total_tokens=10)))

        def client():
            return OpenAI(api_key="mock", max_retries=0,
                          http_client=httpx.Client(transport=httpx.MockTransport(chat)))

        task = self.job, self.path
        with self.assertRaises(APIStatusError):
            execute(task, client)
        checkpoint = self.path.with_suffix(".partial")
        self.assertFalse(self.path.exists())
        self.assertNotIn("private", checkpoint.read_text())
        with self.assertRaises(ValueError):
            execute((replace(self.job, seed=1), self.path), client)
        execute(task, client)
        execute(task, client)
        self.assertFalse(checkpoint.exists())
        self.assertEqual(len(requests), 4)
        self.assertEqual(requests[1][-1]["content"], requests[2][-1]["content"])
        record = self.job.read(self.path)
        self.assertEqual(record["resumes"], [1])
        self.assertEqual(record["tokens"], 30)
        self.assertEqual(gap_at(record, 5), record["gap"])

    def test_invalid_results_are_preserved(self):
        job = replace(self.job, group="Fixed", effort=None)
        execute((job, self.path))
        with self.assertRaises(ValueError):
            execute((replace(job, size=5), self.path))
        record = json.loads(self.path.read_text())
        record["solution"] = []
        damaged = json.dumps(record)
        self.path.write_text(damaged)
        with self.assertRaises(ValueError):
            execute((job, self.path))
        self.assertEqual(self.path.read_text(), damaged)

    def test_canvas_isolation(self):
        chart = Canvas()
        chart.text(1, 2, "a < b & c")
        svg = chart.svg()
        self.assertEqual(ElementTree.fromstring(svg)[1].text, "a < b & c")
        self.assertEqual(svg, chart.svg())
        self.assertEqual(len(ElementTree.fromstring(Canvas().svg())), 1)
