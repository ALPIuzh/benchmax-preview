"""Sphinx configuration for the BenchMAX documentation."""

import importlib
import inspect
import json
import os
import re
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def stage_notebooks():
    """Copy notebooks into the source tree, adjusting their links to the docs.

    Sphinx resolves symlinks outside its source tree, which breaks relative links between notebooks, so generated
    copies are staged instead. The originals stay in notebooks/.
    """
    notebook_sources = ROOT / "notebooks"
    notebook_docs = ROOT / "docs" / "notebooks"
    notebook_docs.mkdir(exist_ok=True)
    for stale in notebook_docs.glob("*.ipynb"):
        if not (notebook_sources / stale.name).exists():
            stale.unlink()
    for notebook in notebook_sources.glob("*.ipynb"):
        content = json.loads(notebook.read_text())
        # Normalized sources omit lexer metadata; notebook cells can still contain IPython shell commands.
        content["metadata"]["language_info"]["pygments_lexer"] = "ipython3"
        for cell in content["cells"]:
            if cell["cell_type"] == "markdown":
                cell["source"] = [line.replace("](../docs/", "](../") for line in cell["source"]]
        (notebook_docs / notebook.name).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n")


project = "BenchMAX"
author = "ALPI Lab"
copyright = "2026, ALPI Lab, University of Zurich"
release = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]

extensions = [
    "myst_nb", "sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.mathjax", "sphinx_copybutton",
    "sphinx_codeautolink",
]
# Link names in code examples and notebooks to their API entries; _static/api-links.js trims and previews them.
codeautolink_concat_default = True
codeautolink_custom_blocks = {"python": "sphinx_codeautolink.clean_ipython"}
# Filled by map_documented_names before codeautolink resolves names.
codeautolink_inventory_map = {}
# codeautolink replaces the cleaner's name with the function itself, which Sphinx cannot cache.
suppress_warnings = ["config.cache"]
myst_enable_extensions = ["amsmath", "dollarmath", "colon_fence"]
myst_heading_anchors = 3
nb_execution_mode = "off"
nb_output_stderr = "warn"
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autoclass_content = "both"
add_module_names = False
python_maximum_signature_line_length = 120
# The docs environment has no JAX; mock it so JAX-only classes such as JAXPolicy can still be documented.
autodoc_mock_imports = ["flax", "jax", "optax"]
# Decorated execution APIs expose synthetic signatures; source defaults cannot be matched to them.
autodoc_preserve_defaults = False
napoleon_google_docstring = True
napoleon_numpy_docstring = False

html_theme = "furo"
html_title = "BenchMAX"
repository_url = "https://github.com/ALPIuzh/benchmax-preview"
repository_branch = "main"
html_context = {"repository_url": repository_url, "repository_branch": repository_branch}
html_static_path = ["_static"]
html_css_files = ["benchmax.css"]
html_js_files = ["api-members.js", "api-links.js"]
templates_path = ["_templates"]
exclude_patterns = ["_build", "README.md"]
html_show_sourcelink = False
html_sidebars = {"**": [
    "sidebar/brand.html", "sidebar/search.html", "sidebar/scroll-start.html", "sidebar/navigation.html",
    "sidebar/ethical-ads.html", "sidebar/scroll-end.html", "sidebar/variant-selector.html", "sidebar/lab.html",
]}
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#244e83",
        "color-brand-content": "#244e83",
        "color-background-primary": "#ffffff",
        "color-background-secondary": "#f6f7f9",
        "color-foreground-primary": "#20252e",
        "color-foreground-secondary": "#525a67",
        "font-stack": '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
        "font-stack--monospace": '"SFMono-Regular", Consolas, "Liberation Mono", monospace',
        "color-api-name": "#244e83",
        "color-api-pre-name": "#525a67",
    },
    "dark_css_variables": {
        "color-brand-primary": "#a4bfe3",
        "color-brand-content": "#a4bfe3",
        "color-background-primary": "#141820",
        "color-background-secondary": "#1b202b",
        "color-foreground-primary": "#edf0f7",
        "color-foreground-secondary": "#b1bacb",
        "color-api-name": "#a4bfe3",
        "color-api-pre-name": "#b1bacb",
    },
    "footer_icons": [{"name": "GitHub", "url": repository_url, "class": "benchmax-github",
                      "html": (ROOT / "docs/_static/github.svg").read_text() + "<span>GitHub</span>"}],
}
pygments_style = "friendly"
pygments_dark_style = "native"
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# Copy executable inputs, not printed notebook results.
copybutton_selector = ".highlight pre:not(.cell_output pre, .cell-output pre)"


def module_readme(module):
    return ROOT / "src" / module.replace(".", "/") / "README.md"


BIBTEX_ENTRY_TYPES = {"software": "software", "article": "article", "conference-paper": "inproceedings"}


def citation_bibtex():
    """Render CITATION.cff as BibTeX, preferring its preferred-citation, so GitHub and the docs cite alike."""
    import yaml

    document = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    work = document.get("preferred-citation", document)
    authors = " and ".join(
        f"{{{author['name']}}}" if "name" in author else f"{author['family-names']}, {author['given-names']}"
        for author in work["authors"]
    )
    date = work.get("date-published") or work.get("date-released")
    year = work.get("year") or (date.year if date else None)
    pages = "--".join(str(work[key]) for key in ("start", "end") if key in work)
    fields = {
        "title": f"{{{work['title']}}}",
        "author": authors,
        "journal": work.get("journal"),
        "booktitle": work.get("collection-title") or work.get("conference", {}).get("name"),
        "volume": work.get("volume"),
        "number": work.get("issue"),
        "pages": pages or None,
        "year": year,
        "doi": work.get("doi"),
        "url": work.get("url") or work.get("repository-code"),
        "version": work.get("version") if work.get("type", "software") == "software" else None,
    }
    entry_type = BIBTEX_ENTRY_TYPES.get(work.get("type", "software"), "misc")
    width = max(len(name) for name, value in fields.items() if value is not None)
    lines = [f"  {name:<{width}} = {{{value}}}," for name, value in fields.items() if value is not None]
    return "\n".join([f"@{entry_type}{{benchmax{year or ''},", *lines, "}"])


def resolve_repository_links(app, docname, source):
    """Reuse module READMEs and resolve their links for the documentation site."""
    if app.env.doc2path(docname).endswith(".md"):
        source[0] = source[0].replace("{{ repository_url }}", app.config.html_context["repository_url"])
        if "{{ citation_bibtex }}" in source[0]:
            app.env.note_dependency(str(ROOT / "CITATION.cff"))
            source[0] = source[0].replace("{{ citation_bibtex }}", citation_bibtex())
        page = Path(app.env.doc2path(docname))

        def readme(match):
            path = module_readme(match[1])
            app.env.note_dependency(str(path))
            content = path.read_text().split("\n", 1)[1].strip()

            def link(match):
                target = urlsplit(match[1])
                if target.scheme or target.netloc or not target.path:
                    return match[0]

                resolved = (path.parent / target.path).resolve()
                destinations = {
                    ROOT / "README.md": ROOT / "docs/getting-started/installation.md",
                    ROOT / "src/benchmax/cli/README.md": ROOT / "docs/getting-started/cli.md",
                }
                for document in (ROOT / "docs/reference").rglob("*.md"):
                    text = document.read_text()
                    for module in re.findall(r"\{\{ readme: ([\w.]+) \}\}", text):
                        destinations[module_readme(module)] = document
                    for module in re.findall(r"^\.\. automodule:: ([\w.]+)", text, re.MULTILINE):
                        module_path = ROOT / "src" / module.replace(".", "/")
                        module_path = module_path / "__init__.py" if module_path.is_dir() else module_path.with_suffix(".py")
                        destinations[module_path] = document
                destination = destinations.get(resolved)
                if resolved.is_relative_to(ROOT / "docs"):
                    destination = resolved
                if resolved.is_relative_to(ROOT / "notebooks"):
                    destination = ROOT / "docs/notebooks" / resolved.name

                if destination:
                    href = Path(os.path.relpath(destination, page.parent)).as_posix()
                    if target.fragment and resolved != ROOT / "README.md":
                        fragment = target.fragment
                        if resolved == ROOT / "src/benchmax/cli/README.md" and fragment == "policy-stores":
                            fragment = "browse-policy-stores"
                        href += "#" + fragment
                else:
                    context = app.config.html_context
                    href = (f"{context['repository_url']}/blob/{context['repository_branch']}/"
                            f"{resolved.relative_to(ROOT).as_posix()}")
                    if target.fragment:
                        href += "#" + target.fragment
                return "](" + href + ")"

            return re.sub(r"\]\(([^)]+)\)", link, content)

        source[0] = re.sub(r"\{\{ readme: ([\w.]+) \}\}", readme, source[0])


def add_api_heading(app, what, name, obj, options, lines):
    """Separate module guides from their generated member documentation."""
    guides = {"benchmax.policy", "benchmax.providers", "benchmax.experts", "benchmax.seeding",
              "benchmax.execution.jobs.reference"}
    if what == "module" and name in guides:
        lines.extend(["", ".. rubric:: Python API", f"   :name: {name}-api", ""])


def _import_documented(name):
    """Import the object a documented name refers to, or return None."""
    parts = name.split(".")
    try:
        value = importlib.import_module(parts[0])
        for index, part in enumerate(parts[1:], start=2):
            if hasattr(value, part):
                value = getattr(value, part)
            elif inspect.ismodule(value):
                value = importlib.import_module(".".join(parts[:index]))
            else:
                return None
    except ImportError:  # Optional dependencies, such as JAX for JAXPolicy, are absent from the docs environment.
        return None

    return value


def map_documented_names(app, env):
    """Point the paths codeautolink resolves at the names the reference documents.

    codeautolink names objects by their defining module (``benchmax.storage.store.Store``) and inherited methods by the
    subclass they are called on (``LocalStore.find_policies``), while the reference documents public re-exports and
    each method once, on the class that defines it.
    """
    documented = set(env.get_domain("py").objects)
    mapping = app.config.codeautolink_inventory_map
    objects = {name: _import_documented(name) for name in documented}
    class_names = {}
    for name, value in objects.items():
        if inspect.isclass(value):
            class_names.setdefault(value, []).append(name)

    for name, value in objects.items():
        if inspect.isfunction(value):
            mapping.setdefault(f"{value.__module__}.{value.__qualname__}", name)
        if not inspect.isclass(value):
            continue

        canonical = f"{value.__module__}.{value.__qualname__}"
        mapping.setdefault(canonical, name)
        for attribute in dir(value):
            if attribute.startswith("_"):
                continue

            owner = next((base for base in value.__mro__ if attribute in vars(base)), None)
            # A class can be documented under several names; use the one that documents this member.
            target = next((f"{owner_name}.{attribute}" for owner_name in class_names.get(owner, ())
                           if f"{owner_name}.{attribute}" in documented), None)
            if target is None:
                continue

            mapping.setdefault(f"{canonical}.{attribute}", target)
            if f"{name}.{attribute}" not in documented:
                mapping.setdefault(f"{name}.{attribute}", target)


def drop_object_base(app, doctree):
    """Omit "Bases: object", which says nothing about a class."""
    from docutils import nodes

    for paragraph in list(doctree.findall(nodes.paragraph)):
        if paragraph.astext().strip() == "Bases: object":
            paragraph.parent.remove(paragraph)


def show_return_type(app, what, name, obj, options, signature, return_annotation):
    """Keep parameter lists compact while showing what functions and methods return."""
    from sphinx.util.typing import stringify_annotation

    if what not in {"function", "method"} or signature is None:
        return None

    try:
        annotation = inspect.signature(obj).return_annotation
    except (TypeError, ValueError):
        return None

    if annotation is inspect.Signature.empty:
        return None

    return signature, stringify_annotation(annotation, mode="smart")


def prepare_syntax_styles(app, pagename, templatename, context, doctree):
    # Furo normally writes this after HTML generation, too late for Sphinx's asset hash.
    from furo import get_pygments_stylesheet

    stylesheet = Path(app.outdir) / "_static" / "pygments.css"
    content = get_pygments_stylesheet()
    if not stylesheet.exists() or stylesheet.read_text() != content:
        stylesheet.parent.mkdir(parents=True, exist_ok=True)
        stylesheet.write_text(content)


def link_instance_attributes():
    """Let codeautolink resolve documented instance fields absent from the class object."""
    from dataclasses import replace
    from sphinx_codeautolink.extension import resolve

    original = resolve.locate_type
    if getattr(original, "_benchmax_attributes", False):
        return

    def locate_type(cursor, components, inventory):
        try:
            return original(replace(cursor), components, inventory)
        except resolve.CouldNotResolve:
            if not components:
                raise

            owner = original(replace(cursor), components[:-1], inventory) if len(components) > 1 else cursor
            if not inspect.isclass(owner.value) or not owner.value.__module__.startswith("benchmax."):
                raise

            for base in owner.value.__mro__:
                target = f"{base.__module__}.{base.__qualname__}.{components[-1]}"
                target = codeautolink_inventory_map.get(target, target)
                if target in inventory:
                    return resolve.Cursor(target, None, instance=True)
            raise

    locate_type._benchmax_attributes = True
    resolve.locate_type = locate_type


def setup(app):
    link_instance_attributes()
    stage_notebooks()
    app.connect("source-read", resolve_repository_links)
    app.connect("html-page-context", prepare_syntax_styles)
    app.connect("autodoc-process-docstring", add_api_heading)
    app.connect("autodoc-process-signature", show_return_type)
    app.connect("doctree-read", drop_object_base)
    app.connect("env-updated", map_documented_names, priority=400)
