from benchopt import BaseDataset, safe_import_context

with safe_import_context() as import_ctx:
    from benchmark_utils.eeg import bnci_matrices


class Dataset(BaseDataset):
    """EEG of BNCI2014_001 (MOABB), for the use cases CSP and AJDC."""

    name = "BNCI2014_001"

    parameters = {"subject": [1], "kind": ["csp", "ajdc"]}

    def __init__(self, subject=1, kind="csp"):
        self.subject = subject
        self.kind = kind

    def get_data(self):
        # no ground truth mixing matrix
        return {"C": bnci_matrices(self.subject, self.kind), "A": None}
