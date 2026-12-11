import importlib.util
import json
import pathlib
import subprocess
from html.parser import HTMLParser

from conftest import REPO


def load_runtime():
    path = REPO / "bin" / "tuzing-runtime.py"
    spec = importlib.util.spec_from_file_location("tuzing_runtime_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def test_runtime_builds_read_only_model_request():
    runtime = load_runtime()
    compiled = {
        "format": "tuzing-document-state-compile-v1",
        "mode": "document_work",
        "project": "alpha",
        "request": "Explain current status",
        "read_order": ["docs/projects/alpha/README.md"],
        "estimated_context_tokens": 20,
        "project_candidates": [],
        "records": [{
            "path": "docs/projects/alpha/README.md",
            "excerpt": "# Alpha\n\nCurrent: state/current.md\n",
        }],
    }
    request = runtime.model_request(compiled)
    assert request["format"] == "tuzing-runtime-request-v1"
    assert request["execution_boundary"]["writes_executed"] is False
    assert [message["role"] for message in request["messages"]] == ["system", "user"]
    assert "docs/projects/alpha/README.md" in request["messages"][1]["content"]


def test_front_door_doctor_reports_complete_package():
    proc = subprocess.run([str(REPO / "bin/tuzing"), "doctor"], cwd=REPO,
                          check=True, capture_output=True, text=True)
    result = json.loads(proc.stdout)
    assert result["package_ready"] is True
    assert result["required_files"]["bin/tuzing-retrieve-examples.py"] is True
    assert result["required_files"]["docs/choice-retrieval.md"] is True
    assert result["write_execution"] is False
    assert result["promotion"] == "compiler-assisted read/orientation only"


def test_front_door_ask_compiles_temporary_project(tmp_path):
    project = tmp_path / "alpha"
    (project / "state").mkdir(parents=True)
    (project / "README.md").write_text(
        "# Alpha\n\nCurrent: `state/current.md`.\n", encoding="utf-8")
    (project / "state/current.md").write_text(
        "# Current\n\nValidation passed. Packaging is next.\n", encoding="utf-8")
    proc = subprocess.run([
        str(REPO / "bin/tuzing"), "ask", "Explain Alpha current status",
        "--project", "alpha", "--projects-root", str(tmp_path),
    ], cwd=REPO, check=True, capture_output=True, text=True)
    result = json.loads(proc.stdout)
    assert result["compiled"]["project"] == "alpha"
    assert result["compiled"]["mode"] == "document_work"
    assert result["execution_boundary"]["writes_executed"] is False
    assert result["messages"]


class SiteParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.hrefs = []
        self.scripts = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if "href" in attrs:
            self.hrefs.append(attrs["href"])
        if tag == "script":
            self.scripts += 1


def test_static_site_has_no_build_or_external_runtime_dependency():
    site = REPO / "site"
    parser = SiteParser()
    parser.feed((site / "index.html").read_text(encoding="utf-8"))
    assert parser.scripts == 0
    assert (site / "style.css").stat().st_size > 1000
    for href in parser.hrefs:
        assert not href.startswith(("http://", "https://", "//"))
        if href.startswith("#"):
            assert href[1:] in parser.ids
        elif not href.startswith("mailto:"):
            assert (site / href).is_file()
