"""Contract tests for the public release surface.

These tests encode the mistakes that actually reached a release: preparation
scripts that were never committed, documentation links pointing at moved files,
unanchored ignore patterns that swallowed source directories, a workflow whose
YAML never parsed, and a vendored package that no import could resolve because
it was never committed.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]

QUICKSTART_SCRIPTS = (
    "scripts/10_data/prepare_all.sh",
    "scripts/10_data/prepare_math.py",
    "scripts/10_data/prepare_code.py",
    "scripts/20_models/download_models.sh",
)

LINKED_DOCS = (
    "README.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.md",
    "CHANGELOG.md",
)

# Directories that hold generated local output and must never be committed.
GENERATED_OUTPUT_DIRS = {"data", "ckpt", "runs", "wandb", "models", "artifacts", "results"}

_MD_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)")
_HTML_TARGET = re.compile(r"(?:href|src)=\"([^\"]+)\"")


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"git is unavailable or this is not a work tree: {exc}")
    return out.stdout


def _tracked_modes() -> Dict[str, str]:
    modes: Dict[str, str] = {}
    for line in _git("ls-files", "-s").splitlines():
        if not line.strip():
            continue
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) >= 1 and path:
            modes[path] = parts[0]
    return modes


def _markdown_files() -> List[Path]:
    files = [REPO_ROOT / name for name in LINKED_DOCS]
    files.extend(sorted((REPO_ROOT / "docs").glob("*.md")))
    return [f for f in files if f.is_file()]


def _all_docs_text() -> str:
    return "\n".join(path.read_text(encoding="utf-8") for path in _markdown_files())


def test_quickstart_scripts_are_tracked() -> None:
    modes = _tracked_modes()
    missing = [path for path in QUICKSTART_SCRIPTS if path not in modes]
    assert not missing, f"Quickstart scripts are not tracked by git: {missing}"


def test_shell_scripts_are_runnable_the_way_the_docs_say() -> None:
    """A non-executable script is fine only if the docs invoke it through bash."""
    modes = _tracked_modes()
    docs = _all_docs_text()

    offenders: List[str] = []
    for path, mode in sorted(modes.items()):
        if not path.startswith("scripts/") or not path.endswith(".sh"):
            continue
        if mode == "100755":
            continue
        if f"bash {path}" in docs:
            continue
        if path.startswith("scripts/_lib/"):
            # Library, sourced rather than executed.
            continue
        offenders.append(path)

    assert not offenders, (
        "These shell scripts are neither executable nor documented as "
        f"`bash <path>`: {offenders}"
    )


def test_every_relative_documentation_link_resolves() -> None:
    broken: List[str] = []
    for path in _markdown_files():
        text = path.read_text(encoding="utf-8")
        targets: Set[str] = set(_MD_LINK.findall(text)) | set(_HTML_TARGET.findall(text))
        for target in targets:
            if target.startswith(("http://", "https://", "mailto:", "#", "data:")):
                continue
            cleaned = target.split("#", 1)[0].split("?", 1)[0].strip()
            if not cleaned:
                continue
            resolved = (path.parent / cleaned).resolve()
            if not resolved.exists():
                broken.append(f"{path.relative_to(REPO_ROOT).as_posix()} -> {target}")

    assert not broken, "Documentation links point at paths that do not exist:\n" + "\n".join(broken)


def test_prose_is_english_without_em_or_en_dashes() -> None:
    script = REPO_ROOT / "scripts" / "90_audit" / "scan_prose.py"
    assert script.is_file(), f"missing {script}"
    result = subprocess.run(
        [sys.executable, "-B", str(script), "--root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_code_map_lists_every_test_file() -> None:
    """The map claims to be the whole suite, so it has to stay the whole suite."""
    code_map = (REPO_ROOT / "docs" / "10_code_map.md").read_text(encoding="utf-8")
    listed = {target.lstrip("./").replace("../", "") for target in _MD_LINK.findall(code_map)}
    actual = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "tests").rglob("test_*.py")
    }
    missing = sorted(actual - listed)
    assert not missing, "docs/10_code_map.md does not list these test files:\n" + "\n".join(missing)


def test_the_upstream_log_names_the_files_that_differ() -> None:
    """A vendored file says in its header whether it was modified, and docs/41 lists
    exactly those files and the ones this repository added."""
    text = (REPO_ROOT / "docs" / "41_changes_from_openrlhf.md").read_text(encoding="utf-8")
    added = re.findall(r"^- `(openrlhf/[^`]+)`", text[text.index("### B.1"):text.index("### B.2")], re.M)
    listed = re.findall(r"^- `(openrlhf/[^`]+)`$", text[text.index("**Complete modified-file list"):text.index("### B.3")], re.M)
    assert added and listed
    tracked = [name for name in _tracked_files() if name.startswith("openrlhf/") and name.endswith(".py")]
    marked = {name for name in tracked
              if "# Modified by the C3 authors" in (REPO_ROOT / name).read_text(encoding="utf-8")}
    assert set(added) <= set(tracked)
    assert sorted(marked - set(added)) == sorted(listed)
    counts = dict(re.findall(r"- \*\*(Added|Modified):\*\* (\d+) files", text))
    assert counts == {"Added": str(len(added)), "Modified": str(len(listed))}


def test_generated_output_ignore_patterns_are_root_anchored() -> None:
    lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    unanchored: List[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("!"):
            continue
        name = line.rstrip("/").lstrip("/")
        if "/" in name:
            continue
        if name in GENERATED_OUTPUT_DIRS and not line.startswith("/"):
            unanchored.append(raw)

    assert not unanchored, (
        "Generated-output ignore patterns must be anchored to the repository root, "
        f"otherwise they also hide nested source directories: {unanchored}"
    )


def test_workflows_parse_and_every_step_has_uses_or_run() -> None:
    workflow_dir = REPO_ROOT / ".github" / "workflows"
    workflows = sorted(list(workflow_dir.glob("*.yml")) + list(workflow_dir.glob("*.yaml")))
    assert workflows, "no workflow files found"

    problems: List[str] = []
    for path in workflows:
        rel = path.relative_to(REPO_ROOT).as_posix()
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            problems.append(f"{rel}: does not parse: {exc}")
            continue
        if not isinstance(doc, dict):
            problems.append(f"{rel}: top level is not a mapping")
            continue
        jobs = doc.get("jobs")
        if not isinstance(jobs, dict) or not jobs:
            problems.append(f"{rel}: has no jobs mapping")
            continue
        for job_name, job in jobs.items():
            if not isinstance(job, dict):
                problems.append(f"{rel}: job {job_name} is not a mapping")
                continue
            steps = job.get("steps")
            if steps is None:
                continue
            if not isinstance(steps, list):
                problems.append(f"{rel}: job {job_name} has a non-list steps value")
                continue
            for index, step in enumerate(steps):
                if not isinstance(step, dict):
                    problems.append(f"{rel}: job {job_name} step {index} is not a mapping")
                    continue
                if "uses" not in step and "run" not in step:
                    problems.append(
                        f"{rel}: job {job_name} step {index} "
                        f"({step.get('name', 'unnamed')}) has neither uses nor run"
                    )

    assert not problems, "Workflow problems:\n" + "\n".join(problems)


# ---------------------------------------------------------------------------
# Intra-repository import resolution
#
# `openrlhf/models/` was imported by nine modules of the vendored subtree and by
# the analysis CLI, yet it was never committed: an unanchored `models/` ignore
# pattern swallowed it. Every fresh clone therefore failed to import the
# training entry point. This test resolves import statements statically, so it
# needs neither the GPU stack nor any third-party package to be installed.
# ---------------------------------------------------------------------------

INTRA_REPO_PACKAGES = ("c3", "openrlhf")


def _tracked_files() -> Set[str]:
    return {line.strip() for line in _git("ls-files").splitlines() if line.strip()}


def _tracked_directories(tracked: Set[str]) -> Set[str]:
    directories: Set[str] = set()
    for path in tracked:
        parts = path.split("/")[:-1]
        for depth in range(1, len(parts) + 1):
            directories.add("/".join(parts[:depth]))
    return directories


def _module_name_for(rel_path: str) -> str:
    parts = rel_path.split("/")
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][: -len(".py")]
    return ".".join(parts)


def _intra_repo_imports(rel_path: str, tree: ast.AST) -> Tuple[List[str], List[str]]:
    """Return (absolute module names imported, structural problems) for one file."""
    module = _module_name_for(rel_path)
    package = module if rel_path.endswith("/__init__.py") else module.rpartition(".")[0]

    names: List[str] = []
    problems: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
            continue

        if not isinstance(node, ast.ImportFrom):
            continue

        if not node.level:
            if node.module:
                names.append(node.module)
            continue

        base = package
        for _ in range(node.level - 1):
            base = base.rpartition(".")[0]
        if not base:
            problems.append(
                f"{rel_path}:{node.lineno}: relative import climbs above the "
                f"top-level package (level={node.level}, module={node.module!r})"
            )
            continue

        head = f"{base}.{node.module}" if node.module else base
        names.append(head)
        if node.module is None:
            # `from . import x` always names submodules, never symbols.
            names.extend(f"{head}.{alias.name}" for alias in node.names if alias.name != "*")

    return names, problems


def _resolves_to_tracked_module(name: str, tracked: Set[str], directories: Set[str]) -> bool:
    stem = name.replace(".", "/")
    return f"{stem}.py" in tracked or f"{stem}/__init__.py" in tracked or stem in directories


def test_every_intra_repository_import_resolves_to_a_tracked_file() -> None:
    """Every `c3.*` and `openrlhf.*` import must resolve inside the release.

    Only the module being imported from is checked. `from pkg import name`
    cannot tell a submodule from a symbol without importing, and importing
    would require the GPU training stack; the module head is enough to catch a
    package that is missing from the release.
    """
    tracked = _tracked_files()
    directories = _tracked_directories(tracked)
    sources = sorted(
        path
        for path in tracked
        if path.endswith(".py") and path.split("/", 1)[0] in INTRA_REPO_PACKAGES
    )
    assert sources, "no tracked python sources found under c3/ or openrlhf/"

    problems: List[str] = []
    unresolved: List[str] = []

    for rel_path in sources:
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        try:
            tree = ast.parse(text, filename=rel_path)
        except SyntaxError as exc:
            problems.append(f"{rel_path}: does not parse: {exc}")
            continue

        names, file_problems = _intra_repo_imports(rel_path, tree)
        problems.extend(file_problems)
        for name in names:
            if name.split(".", 1)[0] not in INTRA_REPO_PACKAGES:
                continue
            if not _resolves_to_tracked_module(name, tracked, directories):
                unresolved.append(f"{rel_path} -> {name}")

    assert not problems, "Import statements could not be analyzed:\n" + "\n".join(problems)
    assert not unresolved, (
        "These imports name a module of this repository that git does not "
        "track, so a fresh clone cannot import them:\n" + "\n".join(sorted(set(unresolved)))
    )


# ---------------------------------------------------------------------------
# Withdrawn import paths
#
# A rename leaves two ways to fail. The first is a new path nothing ships,
# which the test above catches. The second is an old path that outlives its
# retirement: a shim nobody removed, or a file the rename copied instead of
# moving. Then the old spelling keeps importing and quietly means something
# else, which is worse than an import error.
#
# Every retired path is listed, old spelling on the left, and must be gone.
# Release 0.2.0 renamed five modules and kept an alias behind each one; v0.2.4
# removed those five and renamed four packages more with no alias. v0.3.2 deleted
# the aggregation and plotting of the paper's first two versions, which has no
# replacement: None on the right.
# ---------------------------------------------------------------------------

WITHDRAWN_IMPORT_PATHS: Tuple[Tuple[str, Optional[str]], ...] = (
    # Retired in release 0.2.0, removed in v0.2.4.
    ("c3.algorithms.c3", None),
    ("c3.analysis.c3_analysis", "c3.analysis.analysis"),
    ("c3.credit.c3", "c3.credit"),
    ("c3.text_sanitize", "c3.utils.text_sanitize"),
    ("c3.tools.c3_env_smoke", "c3.utils.env_smoke"),
    # Renamed in v0.2.4, with no alias.
    ("c3.integration", "c3.task"),
    ("c3.integration.marl_specs", "c3.task.config"),
    ("c3.integration.task_datasets", "c3.task.datasets"),
    ("c3.mas", "c3.protocol"),
    ("c3.mas.prompt_render", "c3.protocol.prompt_render"),
    ("c3.mas.role_graph", "c3.protocol.role_graph"),
    ("c3.mas.rollout_generator", "c3.protocol.rollout_generator"),
    ("c3.tools", None),
    ("c3.tools.env_smoke", "c3.utils.env_smoke"),
    ("c3.tools.main_results", None),
    ("c3.tools.analysis_results", None),
    ("c3.tools.plot_paper_figures", None),
    ("c3.algorithms", "c3.baselines"),
    ("c3.algorithms.mappo", "c3.baselines.mappo"),
    ("c3.algorithms.magrpo", "c3.baselines.magrpo"),
    ("c3.algorithms.group_baseline", None),
    ("c3.algorithms.registry", "c3.baselines.registry"),
    ("c3.algorithms.utils", "c3.baselines.utils"),
    ("c3.credit.counterfactual", "c3.credit"),
    ("c3.credit.counterfactual.baselines", "c3.credit.role_dag and c3.credit.q_prompt"),
    ("c3.credit.counterfactual.materialize", "c3.credit.materialize"),
    ("c3.credit.counterfactual.prompts", None),
    ("c3.credit.counterfactual.provider", "c3.credit.provider"),
    ("c3.credit.counterfactual.registry", "c3.credit.registry"),
    ("c3.credit.counterfactual.scoring", "c3.credit.scoring"),
    ("c3.credit.counterfactual.types", "c3.credit.types"),
    # Deleted in v0.3.2.
    ("c3.reporting", None),
    ("c3.reporting.main_results", None),
    ("c3.reporting.analysis_results", None),
    ("c3.reporting.plot_paper_figures", None),
    ("c3.analysis.metrics", None),
    ("c3.analysis.rebuild.aggregate_e1c_temp", None),
    ("c3.analysis.rebuild.aggregate_e5", None),
    ("c3.analysis.rebuild.coupling", None),
    ("c3.analysis.rebuild.duplicates", None),
    ("c3.baselines.group_baseline", None),
    ("c3.credit.prompts", None),
)


def test_no_withdrawn_import_path_is_still_a_module_of_this_repository() -> None:
    """Every retired spelling is gone, not merely unused.

    The resolver is the same one the test above uses, so "gone" means exactly
    what "resolves" means there: no tracked file, no tracked package, no
    tracked directory of that name.
    """
    tracked = _tracked_files()
    directories = _tracked_directories(tracked)

    surviving = [
        f"{old} ({'renamed to ' + new if new else 'deleted'})"
        for old, new in WITHDRAWN_IMPORT_PATHS
        if _resolves_to_tracked_module(old, tracked, directories)
    ]

    assert not surviving, (
        "These import paths were retired but git still tracks a module of that "
        "name, so the old spelling keeps working:\n" + "\n".join(surviving)
    )


def test_every_replacement_of_a_withdrawn_path_is_a_module_of_this_repository() -> None:
    """The right-hand column is not decoration: it is the migration table.

    A retirement list whose replacements do not exist sends a reader of the
    CHANGELOG to a path that is not there.
    """
    tracked = _tracked_files()
    directories = _tracked_directories(tracked)

    missing: List[str] = []
    for old, new in WITHDRAWN_IMPORT_PATHS:
        for name in new.split(" and ") if new else ():
            if not _resolves_to_tracked_module(name, tracked, directories):
                missing.append(f"{old} -> {name}")

    assert not missing, (
        "These replacement paths are not tracked, so the migration table points "
        "at nothing:\n" + "\n".join(sorted(set(missing)))
    )
