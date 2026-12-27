"""Turn a trained blend into something that can score one patient at a time.

RankBlend ranks patients against each other, so a lone patient would always get the
same score. Here every score is a percentile within the training population instead,
which makes a prediction independent of who else is in the request.
"""
import numpy as np

from .drift import DriftReference
from .features import build_features, feature_sets
from .models import kaggle_blend


class ReferenceBlend:
    def __init__(self, blend=None):
        self.blend = blend or kaggle_blend()

    def fit(self, X, time, event):
        self.blend.fit(X, time, event)
        for member in self.blend.members:
            if hasattr(member, "model") and hasattr(member.model, "n_jobs"):
                member.model.n_jobs = 1  # starting threads costs more than scoring a few patients
        self.reference = [np.sort(m.predict(X)) for m in self.blend.members]
        return self

    def predict(self, X):
        percentiles = [np.searchsorted(ref, m.predict(X), side="right") / len(ref)
                       for m, ref in zip(self.blend.members, self.reference, strict=True)]
        return np.mean(percentiles, axis=0)


class RiskService:
    """Everything needed to go from raw records to risk: the feature code, the model and the drift reference."""

    def __init__(self, version):
        self.version = version

    def fit(self, patients, tables):
        X = build_features(patients, tables)
        self.columns = feature_sets(X.columns)["history+ecog"]
        self.model = ReferenceBlend().fit(X[self.columns], patients["PROGRESSDAY"], patients["PROGRESS"])
        self.drift = DriftReference().fit(X[self.columns])
        self.n_train = len(X)
        return self

    def features(self, patients, tables):
        # The same function as in training, so the two can never disagree.
        return build_features(patients, tables)[self.columns]

    def predict(self, patients, tables):
        return self.model.predict(self.features(patients, tables))
