"""Smoke test for scripts/compare_heads.py: the across-draws head sweep runs and aggregates.

Drives main() end to end on small synthetic embeddings (so the logistic fits are fast), with the
cached-embeddings loader monkeypatched out. Skipped where numpy/scikit-learn are absent.
"""

import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

import compare_heads  # noqa: E402  (scripts/ is on sys.path via conftest)


def _synthetic(rng, n_sites=6, per_class_per_site=12, dim=8):
    """Separable 3-class Gaussian crops spread across `n_sites` sites, every class at every site
    (so any site-disjoint draw keeps all classes on both sides). Returns the
    (features, labels, paths, locations) tuple pooled_features_and_locations yields."""
    centers = rng.normal(size=(3, dim)) * 5.0
    features, labels, locations = [], [], []
    for site in range(n_sites):
        for c in range(3):
            for _ in range(per_class_per_site):
                features.append(centers[c] + rng.normal(size=dim))
                labels.append(f"c{c}")
                locations.append(f"S{site}")
    paths = [f"p{i}" for i in range(len(labels))]
    return np.asarray(features), labels, paths, locations


def test_compare_heads_runs_and_reports_all_heads(tmp_path, monkeypatch):
    data = _synthetic(np.random.default_rng(0))
    monkeypatch.setattr(compare_heads, "pooled_features_and_locations", lambda *a, **k: data)
    out = tmp_path / "head_comparison.md"
    monkeypatch.setattr(sys, "argv", ["compare_heads", "--seeds", "2", "--out", str(out)])

    compare_heads.main()

    text = out.read_text()
    assert "# Head comparison across 2" in text
    assert "Highest at default settings" in text  # the default-settings leader is named
    for head in ("linear", "linear+balanced", "linear+logit-adjust", "prototype"):
        assert head in text  # every candidate head is in the summary table


def test_compare_heads_tuned_emits_default_vs_tuned(tmp_path, monkeypatch):
    data = _synthetic(np.random.default_rng(1))
    monkeypatch.setattr(compare_heads, "pooled_features_and_locations", lambda *a, **k: data)
    out = tmp_path / "head_comparison.md"
    monkeypatch.setattr(
        sys, "argv", ["compare_heads", "--tuned", "--seeds", "2", "--out", str(out)]
    )

    compare_heads.main()

    text = out.read_text()
    assert "Matched tuning (equal budget)" in text
    assert "wins default -> tuned" in text  # the default-vs-tuned column is present
    # Every head reports a tuned choice (C=, tau=, or temp=).
    for token in ("C=", "tau=", "temp="):
        assert token in text
