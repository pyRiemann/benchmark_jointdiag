import numpy as np
import pytest

from benchmark_utils import eeg


@pytest.fixture
def fake_epochs(monkeypatch, tmp_path):
    """Synthetic epochs instead of MOABB, and an empty cache."""
    rng = np.random.RandomState(0)
    X = rng.randn(12, 5, 500)
    y = np.repeat(["a", "b", "c", "d"], 3)
    monkeypatch.setattr(eeg, "_epochs", lambda subject: (X, y))
    monkeypatch.setattr(eeg, "CACHE_DIR", tmp_path)


def test_bnci_csp_class_means(fake_epochs):
    C = eeg.bnci_matrices(1, "csp")
    assert C.shape == (4, 5, 5)
    np.testing.assert_allclose(C, np.swapaxes(C, 1, 2))


def test_bnci_ajdc_cospectra_whitened(fake_epochs, tmp_path):
    C = eeg.bnci_matrices(1, "ajdc")
    assert C.shape[1:] == (5, 5) and len(C) > 1
    np.testing.assert_allclose(C.mean(axis=0), np.eye(5), atol=1e-10)
    np.testing.assert_allclose(eeg.bnci_matrices(1, "ajdc"), C)  # cached
    assert (tmp_path / "BNCI2014_001_1_ajdc.npz").exists()


def test_bnci_unknown_kind(fake_epochs):
    with pytest.raises(ValueError, match="Unknown kind"):
        eeg.bnci_matrices(1, "abc")
