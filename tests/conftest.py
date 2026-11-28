from pathlib import Path

import pytest

from skillrag.domain import SkillLibrary
from skillrag.tasks import load

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def lib():
    return SkillLibrary.from_yaml(ROOT / "data/skills.yaml")


@pytest.fixture(scope="session")
def large_lib():
    return SkillLibrary.from_yaml(ROOT / "data/skills_large.yaml")


@pytest.fixture(scope="session")
def tasks():
    return load(ROOT / "data/tasks_heldout.jsonl")
