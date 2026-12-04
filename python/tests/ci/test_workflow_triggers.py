# SPDX-FileCopyrightText: 2025 AlayaDB.AI
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Static checks for GitHub Actions workflow triggers."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github" / "workflows"


def _triggers(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        workflow = yaml.safe_load(handle)
    # PyYAML follows YAML 1.1 and reads the bare `on` key as the boolean True.
    triggers = workflow.get("on", workflow.get(True))
    if isinstance(triggers, str):
        return {triggers: None}
    if isinstance(triggers, list):
        return dict.fromkeys(triggers)
    return triggers or {}


def test_no_workflow_uses_pull_request_target() -> None:
    """GitHub blocks pull_request_target in public repositories by default since 2026-12-02."""
    offenders = [path.name for path in sorted(WORKFLOWS.glob("*.y*ml")) if "pull_request_target" in _triggers(path)]
    assert offenders == []


def test_pr_title_checker_reruns_when_the_title_changes() -> None:
    triggers = _triggers(WORKFLOWS / "pr-title-checker.yaml")
    assert {"opened", "reopened", "edited", "synchronize"} <= set(triggers["pull_request"]["types"])
