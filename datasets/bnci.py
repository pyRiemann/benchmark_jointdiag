import moabb  # noqa: F401, used by bnci_matrices: dependency group eeg
from benchopt import BaseDataset

from benchmark_utils.eeg import bnci_matrices


class Dataset(BaseDataset):
    """EEG of BNCI2014_001 (MOABB), for the use cases CSP and AJDC."""

    name = "BNCI2014_001"

    requirements = ["pip::moabb"]
    parameters = {"subject": [1], "kind": ["csp", "ajdc"]}

    def get_data(self):
        # no ground truth mixing matrix
        return {"C": bnci_matrices(self.subject, self.kind), "A": None}
