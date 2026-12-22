"""The exploratory learning-rate sensitivity tables regenerate from the committed metrics."""

import re
from pathlib import Path

import pytest

from whydrift.analysis import lr_sensitivity as L

ROOT = Path(__file__).resolve().parents[1]
LR_RUNS = ROOT / "results" / "lr_sensitivity" / "runs"


@pytest.mark.skipif(not LR_RUNS.exists(), reason="no lr_sensitivity runs")
def test_make_writes_table_and_macros(tmp_path):
    n = L.make(ROOT / "runs", LR_RUNS, tmp_path, tmp_path / "summary.json")
    table = (tmp_path / "t5_lr_sensitivity.tex").read_text()
    macros = (tmp_path / "numbers_lr.tex").read_text()
    assert table.count("\\\\") == 1 + 1 + 12 + 6  # header rows + 12 models + 6 verdict rows
    assert all(re.fullmatch("[A-Za-z]+", k) for k in n)
    assert all(f"\\newcommand{{\\{k}}}" in macros for k in n)
    # committed copy in report/tables matches a fresh regeneration
    assert (ROOT / "report" / "tables" / "numbers_lr.tex").read_text() == macros
    assert (ROOT / "report" / "tables" / "t5_lr_sensitivity.tex").read_text() == table


def test_tex_minus():
    assert L._tex("-1.38 [-0.21, 0.14]") == "\\ensuremath{-}1.38 [\\ensuremath{-}0.21, 0.14]"
