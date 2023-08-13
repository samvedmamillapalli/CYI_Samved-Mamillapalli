from __future__ import annotations

import os
import py_compile
import subprocess
import sys
from pathlib import Path

import pytest


NOTEBOOK_SCRIPTS = [
    Path("notebooks/01_data_exploration.py"),
    Path("notebooks/02_preprocessing.py"),
    Path("notebooks/03_model_training.py"),
    Path("notebooks/04_nlp_similarity.py"),
    Path("notebooks/05_results_analysis.py"),
]


def test_notebook_scripts_are_structurally_valid():
    for script in NOTEBOOK_SCRIPTS:
        py_compile.compile(str(script), doraise=True)


@pytest.mark.skipif(
    os.getenv("RUN_NOTEBOOK_EXEC_SMOKE", "0") != "1",
    reason="Enable RUN_NOTEBOOK_EXEC_SMOKE=1 to execute notebook scripts in CI/local smoke runs.",
)
def test_notebook_scripts_execute_with_demo_inputs():
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    for script in NOTEBOOK_SCRIPTS:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=Path.cwd(),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, (
            f"Notebook script failed: {script}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
