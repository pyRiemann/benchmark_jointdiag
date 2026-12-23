import numpy as np
from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "Simulated"

    parameters = {
        "n_matrices, n_features, noise_level": [(100, 5, 0.01), (100, 5, 0.1)],
        "cond": [None],
    }
    test_config = {"n_matrices": 20, "n_features": 4, "noise_level": 0.01}

    def get_data(self):
        # same draw for every parameter value, another one per repetition
        rng = np.random.RandomState(self.get_seed(use_repetition=True))
        diagonals = rng.uniform(size=(self.n_matrices, self.n_features))
        A = rng.randn(self.n_features, self.n_features)  # mixing matrix
        if self.cond is not None:  # condition number of the mixing matrix
            U, _, Vt = np.linalg.svd(A)
            s = np.logspace(0, -np.log10(self.cond), self.n_features)
            A = (U * s) @ Vt
        C = (A[None, :, :] * diagonals[:, None, :]) @ A.T  # clean dataset
        N = self.noise_level * rng.randn(
            self.n_matrices, self.n_features, self.n_features
        )
        # create random psd matrices and add them to C
        N = N @ np.transpose(N, axes=(0, 2, 1))
        C += N
        return {"C": C, "A": A}
