import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT / "examples" / "projects"
REQUEST = "What is the current state of the greenhouse dashboard, and what should I check next?"


def run(script, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / "bin" / script), *args],
        cwd=ROOT, capture_output=True, text=True,
    )


class QuickstartTest(unittest.TestCase):
    def test_compiler_selects_current_and_router(self):
        result = run("tuzing-doc-compile.py", REQUEST, "--projects-root", str(PROJECTS),
                     "--project", "greenhouse", "--max-records", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        state = json.loads(result.stdout)
        self.assertEqual(state["mode"], "document_work")
        self.assertEqual([r["role"] for r in state["records"]], ["current", "router"])
        self.assertEqual([Path(p).name for p in state["omitted_records"]], ["history.md"])
        self.assertIn("missing samples appear as gaps", state["records"][0]["excerpt"])

    def test_compiler_reports_exact_omissions_when_router_is_forced(self):
        result = run("tuzing-doc-compile.py", REQUEST, "--projects-root", str(PROJECTS),
                     "--project", "greenhouse", "--max-records", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        state = json.loads(result.stdout)
        self.assertEqual([r["role"] for r in state["records"]], ["router"])
        self.assertEqual({Path(p).name for p in state["omitted_records"]}, {"current.md", "history.md"})

    def test_runtime_emits_messages_without_an_endpoint(self):
        result = run("tuzing-runtime.py", REQUEST, "--projects-root", str(PROJECTS),
                     "--project", "greenhouse")
        self.assertEqual(result.returncode, 0, result.stderr)
        packet = json.loads(result.stdout)
        self.assertEqual([m["role"] for m in packet["messages"]], ["system", "user"])
        self.assertIn("missing samples appear as gaps", packet["messages"][1]["content"])
        self.assertNotIn("provider_response", packet)
        self.assertFalse(packet["execution_boundary"]["writes_executed"])

    def test_greeting_does_not_need_a_workspace(self):
        result = run("tuzing-doc-compile.py", "hello", "--projects-root", str(PROJECTS / "absent"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["records"], [])

    def test_invalid_budget_has_a_usage_error(self):
        result = run("tuzing-doc-compile.py", REQUEST, "--max-records", "0")
        self.assertEqual(result.returncode, 2)
        self.assertIn("limits must be positive", result.stderr)
