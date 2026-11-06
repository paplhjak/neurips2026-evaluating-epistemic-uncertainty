"""Tests of the SLURM array task-id to (method, seed) mapping in ``cluster/slurm/run_grid.sh``.

The script maps ``SLURM_ARRAY_TASK_ID`` in 0..11 to the method
``METHODS[task_id / 3]`` with ``METHODS = (mc_dropout, evidential, ddu,
ensemble)`` and to the seed ``task_id % 3``. A wrong index assignment would
train the wrong method on the wrong seed without any other failure, so the
tests replay the script's arithmetic in bash, compare the resolved values
with a fixed table, and check that the script contains the same arithmetic.

``bash -n`` is also run on ``run_grid.sh``, so that a syntax error is caught
at test time rather than after ``sbatch``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RUN_GRID = (
    _REPO_ROOT
    / "experiments"
    / "epistemic_eval"
    / "cluster"
    / "slurm"
    / "run_grid.sh"
)

# (TASK_ID, expected_method, expected_seed): the task-id layout stated in
# the header of run_grid.sh. The tests assert that the bash arithmetic of
# the script reproduces this table.
_EXPECTED: list[tuple[int, str, int]] = [
    (0, "mc_dropout", 0),
    (1, "mc_dropout", 1),
    (2, "mc_dropout", 2),
    (3, "evidential", 0),
    (4, "evidential", 1),
    (5, "evidential", 2),
    (6, "ddu", 0),
    (7, "ddu", 1),
    (8, "ddu", 2),
    (9, "ensemble", 0),
    (10, "ensemble", 1),
    (11, "ensemble", 2),
]


def test_run_grid_script_syntax() -> None:
    """``bash -n run_grid.sh`` succeeds; the script is parseable."""
    result = subprocess.run(  # noqa: S603
        ["bash", "-n", str(_RUN_GRID)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_run_grid_script_is_executable() -> None:
    """The script has the executable bit set (so ``bash run_grid.sh`` works)."""
    import os
    assert os.access(_RUN_GRID, os.X_OK), (
        f"{_RUN_GRID} is not executable; run `chmod +x` on it."
    )


def _resolve_via_bash(task_id: int) -> tuple[str, int]:
    """Re-run run_grid.sh's mapping arithmetic for a given TASK_ID.

    run_grid.sh itself is not executed: it changes into
    ``$EUEVAL_PROBLY_RECORD`` and builds a uv environment. Instead, the
    METHODS/METHOD_IDX/SEED snippet of the script is replayed;
    ``test_mapping_snippet_matches_script_text`` (below) checks that the
    snippet matches the script's source.
    """
    snippet = f"""
        METHODS=("mc_dropout" "evidential" "ddu" "ensemble")
        METHOD_IDX=$(( {task_id} / 3 ))
        SEED=$(( {task_id} % 3 ))
        METHOD="${{METHODS[$METHOD_IDX]}}"
        echo "$METHOD $SEED"
    """
    result = subprocess.run(  # noqa: S603
        ["bash", "-c", snippet],
        capture_output=True,
        text=True,
        check=True,
    )
    method, seed_str = result.stdout.strip().split()
    return method, int(seed_str)


@pytest.mark.parametrize(("task_id", "expected_method", "expected_seed"), _EXPECTED)
def test_task_id_maps_to_expected_method_and_seed(
    task_id: int, expected_method: str, expected_seed: int
) -> None:
    """Each of the 12 task ids resolves to its (method, seed) in ``_EXPECTED``."""
    method, seed = _resolve_via_bash(task_id)
    assert method == expected_method
    assert seed == expected_seed


def test_mapping_snippet_matches_script_text() -> None:
    """The mapping arithmetic in this test file matches run_grid.sh.

    The parametrized test above replays its own copy of the snippet in
    ``_resolve_via_bash`` and would not notice a change of the script,
    such as a reordering of ``METHODS``. This test checks that each line
    of the snippet, with ``SLURM_ARRAY_TASK_ID`` in place of the task id,
    appears verbatim in ``run_grid.sh``.
    """
    script_text = _RUN_GRID.read_text()
    # Each fragment must appear verbatim in the script, so any edit of
    # the mapping in run_grid.sh (e.g. swapping ``ensemble`` and
    # ``ddu``) fails this test.
    expected_fragments = [
        'METHODS=("mc_dropout" "evidential" "ddu" "ensemble")',
        "METHOD_IDX=$(( SLURM_ARRAY_TASK_ID / 3 ))",
        "SEED=$(( SLURM_ARRAY_TASK_ID % 3 ))",
        'METHOD="${METHODS[$METHOD_IDX]}"',
    ]
    for frag in expected_fragments:
        assert frag in script_text, (
            f"missing fragment in run_grid.sh: {frag!r}"
        )


def test_array_size_matches_grid_size() -> None:
    """``#SBATCH --array=0-11`` matches the grid of 4 methods x 3 seeds = 12 tasks."""
    script_text = _RUN_GRID.read_text()
    assert "#SBATCH --array=0-11" in script_text
    # 4 methods x 3 seeds = 12; the array is inclusive 0..11.
    assert len(_EXPECTED) == 12


def test_locked_method_configs_referenced_not_dryrun() -> None:
    """run_grid.sh reads the method configs ``configs/methods/<method>.yaml``.

    These configs hold the full training settings of the grid; the test
    also checks that the script references no reduced-config variant
    with fewer epochs or ensemble members.
    """
    script_text = _RUN_GRID.read_text()
    assert "configs/methods/${METHOD}.yaml" in script_text
    assert "_dryrun.yaml" not in script_text


def test_oracle_pinned_to_seed_zero() -> None:
    """All tasks of the grid read the seed-0 oracle run.

    The CIFAR-10H test set and its annotator distribution p* do not
    depend on the seed, and one oracle run holds the realized
    components for all losses, so the script globs the seed-0 oracle
    run and all 12 tasks share it.
    """
    script_text = _RUN_GRID.read_text()
    assert "_main_oracle_${DATASET_NAME}_seed0" in script_text
