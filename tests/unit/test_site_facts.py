"""
Unit tests for the site's spend rule: a run's cost is the fuller of its call log and its bill.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "site"))
from facts import run_spend

pytestmark = pytest.mark.unit


def write(folder: Path, calls: list[float] | None, bill: float | None, billed_calls: int = 0) -> Path:
    """A run folder with the given call costs and bill."""
    folder.mkdir()
    if calls is not None:
        (folder / "calls.jsonl").write_text("\n".join(json.dumps({"usd": u}) for u in calls))
    if bill is not None:
        (folder / "results.json").write_text(json.dumps({"bill": {"spent_usd": bill, "calls": billed_calls}}))
    return folder


class TestRunSpend:
    """What one run folder cost."""

    def test_calls_without_a_bill_are_summed(self, tmp_path: Path) -> None:
        """A run with only a call log costs the sum of its calls."""
        assert run_spend(write(tmp_path / "r", [0.25, 0.5], None)) == (0.75, 2)

    def test_bill_counts_when_calls_were_not_kept(self, tmp_path: Path) -> None:
        """A run whose calls were not kept costs its bill, and counts the bill's calls."""
        assert run_spend(write(tmp_path / "r", None, 1.5, 7)) == (1.5, 7)

    def test_the_larger_record_wins(self, tmp_path: Path) -> None:
        """When the call log shows more than the bill, the call log counts."""
        assert run_spend(write(tmp_path / "r", [0.5, 0.5], 0.75, 2)) == (1.0, 2)
