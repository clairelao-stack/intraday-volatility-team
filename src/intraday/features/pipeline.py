"""B: stateless past-only features plus fold-fitted feature transforms."""
def build_features(panel, *, windows=(1,5,15,30)):
    """Exclude targets; leave trained normalizers to model Pipeline."""
    raise NotImplementedError("B2/B3: implement four feature groups and availability checks")
