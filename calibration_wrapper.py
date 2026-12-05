# calibration_wrapper.py
"""
Reusable wrapper: applies Platt-scaling sigmoid on top of a base LR.
Must be in its own module so pickled objects can be loaded from any script.
"""
from sklearn.linear_model import LogisticRegression as PlattLR


class CalibratedLRWrapper:
    """Wraps a fitted base LR with a Platt-scaling sigmoid on top."""
    def __init__(self, base, platt):
        self.base = base
        self.platt = platt

    def predict_proba(self, X):
        scores = self.base.decision_function(X).reshape(-1, 1)
        return self.platt.predict_proba(scores)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)