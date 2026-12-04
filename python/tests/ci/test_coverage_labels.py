# SPDX-FileCopyrightText: 2025 AlayaDB.AI
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Static checks that the C++ coverage job runs every test it builds."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
COVERAGE_SCRIPT = ROOT / "scripts" / "ci" / "codecov" / "gnu_codecoverage.sh"
CODECOV_WORKFLOW = ROOT / ".github" / "workflows" / "codecov.yaml"
TESTS = ROOT / "tests"

_CALL = re.compile(r"\b(alaya_cc_target|alaya_add_test)\s*\((.*?)\)", re.S)
_KEYWORDS = {"NAME", "TARGET", "FILTER", "TIMEOUT", "WORKING_DIRECTORY", "LABELS", "SRCS", "GTEST", "DEPS"}


def _coverage_targets() -> set[str]:
    script = COVERAGE_SCRIPT.read_text(encoding="utf-8")
    block = re.search(r"COVERAGE_TARGETS=\((.*?)\)", script, re.S)
    assert block is not None
    return set(block.group(1).split())


def _default_labels() -> str:
    script = COVERAGE_SCRIPT.read_text(encoding="utf-8")
    match = re.search(r'CTEST_LABELS="\$\{CTEST_LABELS:-([^}]*)\}"', script)
    assert match is not None
    return match.group(1)


def _keyword_args(body: str) -> dict[str, list[str]]:
    args: dict[str, list[str]] = {}
    current = "_positional"
    for token in body.split():
        if token in _KEYWORDS:
            current = token
            args.setdefault(current, [])
        else:
            args.setdefault(current, []).append(token)
    return args


def _cmake_calls():
    for cmake in sorted(TESTS.rglob("CMakeLists.txt")):
        text = re.sub(r"#.*", "", cmake.read_text(encoding="utf-8"))
        for kind, body in _CALL.findall(text):
            yield cmake.parent, kind, _keyword_args(body)


def _registered_tests() -> list[dict[str, list[str]]]:
    return [args for _, kind, args in _cmake_calls() if kind == "alaya_add_test"]


def test_workflow_and_script_use_the_same_labels() -> None:
    workflow = yaml.safe_load(CODECOV_WORKFLOW.read_text(encoding="utf-8"))
    assert workflow["jobs"]["codecov-cpp"]["env"]["CTEST_LABELS"] == _default_labels()


def test_every_test_built_for_coverage_carries_a_coverage_label() -> None:
    labels = set(_default_labels().split("|"))
    targets = _coverage_targets()
    missed = [
        test["NAME"][0]
        for test in _registered_tests()
        if test["TARGET"][0] in targets
        and "performance" not in test.get("LABELS", [])
        and not labels & set(test.get("LABELS", []))
    ]
    assert missed == []


def test_every_gtest_suite_of_a_filtered_target_is_registered() -> None:
    sources = {
        args["_positional"][0]: [directory / src for src in args.get("SRCS", [])]
        for directory, kind, args in _cmake_calls()
        if kind == "alaya_cc_target"
    }
    filters: dict[str, list[str]] = {}
    for test in _registered_tests():
        if "FILTER" in test:
            filters.setdefault(test["TARGET"][0], []).append(test["FILTER"][0])

    unregistered = []
    for target, patterns in filters.items():
        suites = set()
        for src in sources[target]:
            suites |= set(re.findall(r"^TEST(?:_F)?\(\s*(\w+)\s*,", src.read_text(encoding="utf-8"), re.M))
        prefixes = {pattern.removesuffix(".*") for pattern in patterns}
        unregistered += [f"{target}:{suite}" for suite in sorted(suites - prefixes)]
    assert unregistered == []
