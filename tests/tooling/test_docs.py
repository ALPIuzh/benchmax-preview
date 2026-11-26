"""Checks that keep the documentation sources consistent without building the site."""

import ast
import importlib.util
import json
import re
from pathlib import Path

import pytest

from tests import REPOSITORY

PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
NOTEBOOKS = sorted((REPOSITORY / "notebooks").glob("*.ipynb"))
MARKDOWN_PAGES = sorted(
    [*(REPOSITORY / "docs").glob("**/*.md"), *(REPOSITORY / "src/benchmax").glob("**/README.md")]
)
MARKDOWN_PAGES = [page for page in MARKDOWN_PAGES if "_build" not in page.parts]


def docs_configuration():
    spec = importlib.util.spec_from_file_location("docs_conf", REPOSITORY / "docs/conf.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_notebook_is_in_the_navigation() -> None:
    index = (REPOSITORY / "docs/index.md").read_text()
    listed = set(re.findall(r"^notebooks/([\w-]+)$", index, re.MULTILINE))

    assert listed == {notebook.stem for notebook in NOTEBOOKS}


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_opens_with_its_title(notebook: Path) -> None:
    first_cell = json.loads(notebook.read_text())["cells"][0]

    assert first_cell["cell_type"] == "markdown"
    assert "".join(first_cell["source"]).startswith("# ")


@pytest.mark.parametrize("page", MARKDOWN_PAGES, ids=lambda path: str(path.relative_to(REPOSITORY)))
def test_python_examples_are_valid_python(page: Path) -> None:
    # Code links and previews are only generated for examples that parse.
    for block in PYTHON_BLOCK.findall(page.read_text()):
        ast.parse(block)


def test_citation_renders_the_software_entry() -> None:
    bibtex = docs_configuration().citation_bibtex()

    assert bibtex.startswith("@software{benchmax,")
    assert "title   = {{BenchMAX: Exploitability Benchmark" in bibtex


def test_citation_prefers_a_published_paper(tmp_path: Path) -> None:
    configuration = docs_configuration()
    (tmp_path / "CITATION.cff").write_text((REPOSITORY / "CITATION.cff").read_text() + """
preferred-citation:
  type: article
  title: "BenchMAX"
  authors:
    - family-names: Doe
      given-names: Jane
  journal: Journal of Benchmarks
  year: 2027
""")
    configuration.ROOT = tmp_path

    bibtex = configuration.citation_bibtex()

    assert bibtex.startswith("@article{benchmax2027,")
    assert "author  = {Doe, Jane}" in bibtex
    assert "journal = {Journal of Benchmarks}" in bibtex


def test_code_links_resolve_only_documented_instance_attributes(monkeypatch) -> None:
    resolve = pytest.importorskip("sphinx_codeautolink.extension.resolve")
    from benchmax.core import Game

    # Restore the resolver after testing the documentation-only compatibility shim.
    monkeypatch.setattr(resolve, "locate_type", resolve.locate_type)
    docs_configuration().link_instance_attributes()
    cursor = resolve.Cursor("benchmax.core.Game", Game, instance=True)
    target = "benchmax.core.Game.name"

    assert resolve.locate_type(cursor, ("name",), {target}).location == target
    with pytest.raises(resolve.CouldNotResolve):
        resolve.locate_type(cursor, ("missing_field",), {target})
    assert not hasattr(Game, "name")
