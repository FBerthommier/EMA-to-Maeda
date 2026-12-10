"""Fast CI regression test built on tests/reference_stats.json.

Two complementary checks:

1. **Fixture integrity** (runs anywhere, no data needed) — the JSON
   fixture is a valid, internally consistent summary of the Figure 2a/2b
   statistics: labels/means/stds line up, ``mean_diff == mean_a -
   mean_b``, Holm p-values are >= raw p-values, significance flags are
   coherent. Any hand-edit or regeneration drift of the fixture is
   caught here.
2. **Statistics regression** (needs the archived ``data/`` tree, also
   git-tracked) — the Figure 2a/2b analyses are recomputed from the
   archived intermediate data (126 correlations from the archived
   PM/MPF/MPFR npy files, ~10 s, no CTW re-run) and compared with the
   fixture to 1e-9. Same numbers as
   ``test_reproducibility.py::test_statistics_match_reference``, but as
   a standalone test with no heavy session fixture, so a CI workflow can
   run it alone on every push.

Run:
    python -m pytest tests/test_reference_stats.py -q
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
FIGURES_DIR = REPO_ROOT / "figures"
REFERENCE_STATS_PATH = Path(__file__).resolve().parent / "reference_stats.json"

# Same tolerance as the heavy reproducibility suite.
STATS_ATOL = 1e-9


def load_reference_stats():
    """Load the reference statistics fixture."""
    with open(REFERENCE_STATS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# 1. Fixture integrity (no data required)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("figure, n_labels, n_ttests", [("fig2a", 12, 6),
                                                        ("fig2b", 6, 3)])
def test_reference_stats_fixture_integrity(figure, n_labels, n_ttests):
    """The JSON fixture is complete and internally consistent."""
    stats = load_reference_stats()[figure]

    assert len(stats["violin_labels"]) == n_labels
    assert len(stats["means"]) == n_labels
    assert len(stats["stds"]) == n_labels
    assert len(stats["ttests"]) == n_ttests
    # labels alternate condition A / condition B per parameter
    assert all(label.startswith(("A/", "B/"))
               for label in stats["violin_labels"])

    assert all(np.isfinite(stats["means"]))
    assert all(np.isfinite(stats["stds"]))
    assert all(std >= 0 for std in stats["stds"])

    ttest_names = [row["name"] for row in stats["ttests"]]
    for row in stats["ttests"]:
        # every field present and finite
        for key in ("mean_a", "mean_b", "mean_diff", "t_stat", "p_raw",
                    "p_holm"):
            assert key in row and np.isfinite(row[key]), \
                f"{figure}/{row.get('name')}/{key} missing or non-finite"
        # mean_diff is exactly the difference of the reported means
        assert abs(row["mean_diff"] - (row["mean_a"] - row["mean_b"])) \
            <= 1e-9, f"{figure}/{row['name']}: mean_diff inconsistent"
        # Holm-corrected p-values can only be larger than the raw ones
        assert row["p_holm"] >= row["p_raw"], \
            f"{figure}/{row['name']}: p_holm < p_raw"
        assert isinstance(row["significant"], bool)
        # significance flag coherent with the corrected p-value (alpha 0.05)
        assert row["significant"] == (row["p_holm"] < 0.05), \
            f"{figure}/{row['name']}: significance flag inconsistent"
        # the t-test means must match the corresponding violin columns
        condition_a = stats["violin_labels"].index(f"A/{row['name']}")
        condition_b = stats["violin_labels"].index(f"B/{row['name']}")
        assert abs(row["mean_a"] - stats["means"][condition_a]) <= 1e-9
        assert abs(row["mean_b"] - stats["means"][condition_b]) <= 1e-9
    assert ttest_names == sorted(set(ttest_names), key=ttest_names.index), \
        "duplicate t-test rows"


# ---------------------------------------------------------------------------
# 2. Statistics recomputed from the archived data (CI regression)
# ---------------------------------------------------------------------------
ARCHIVE_PRESENT = (DATA_DIR / "copyparam" / "CP_2012.npy").exists()

requires_archive = pytest.mark.skipif(
    not ARCHIVE_PRESENT,
    reason="archived data/ tree not present (fixture-only CI mode)")


def load_figure_module(module_name):
    """Import one figure script as a module (they are not a package)."""
    path = FIGURES_DIR / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def figure_statistics():
    """Compute the Figure 2a/2b analyses once from the archived data."""
    stats = {}
    for module_name, indices, params, row_label in (
            ("fig2a_articulatory_correlations",
             [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)],
             ["J", "B", "D", "T", "LP", "LH"], "Param"),
            ("fig2b_formant_correlations",
             [(0, 1), (2, 3), (4, 5)], ["F1", "F2", "F3"], "Formant")):
        module = load_figure_module(module_name)
        corr = module.compute_all_correlations()
        ttests = module.paired_ttests_holm(corr, indices, params,
                                           row_label=row_label)
        stats[module_name[:5]] = {
            "means": np.mean(corr, axis=0),
            "stds": np.std(corr, axis=0),
            "ttests": ttests,
        }
    return stats


@pytest.mark.parametrize("figure", ["fig2a", "fig2b"])
@requires_archive
def test_statistics_match_reference_fixture(figure_statistics, figure):
    """Recomputed Figure 2a/2b statistics match the JSON fixture to 1e-9."""
    reference = load_reference_stats()[figure]
    computed = figure_statistics[figure]

    assert np.allclose(computed["means"], reference["means"],
                       atol=STATS_ATOL, rtol=0)
    assert np.allclose(computed["stds"], reference["stds"],
                       atol=STATS_ATOL, rtol=0)
    assert computed["means"].shape[0] == len(reference["violin_labels"])

    for computed_row, reference_row in zip(computed["ttests"],
                                           reference["ttests"]):
        assert computed_row["name"] == reference_row["name"]
        for key in ("mean_a", "mean_b", "mean_diff", "t_stat", "p_raw",
                    "p_holm"):
            assert abs(computed_row[key] - reference_row[key]) \
                <= STATS_ATOL, \
                f"{figure}/{computed_row['name']}/{key}"
        assert bool(computed_row["significant"]) == \
            bool(reference_row["significant"])
