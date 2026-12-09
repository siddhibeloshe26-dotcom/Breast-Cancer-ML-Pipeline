
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X)

        cell_uniformity = (
            X[:, 1] + X[:, 2]
        ) / 2

        abnormality_score = np.mean(X, axis=1)

        return np.column_stack([
            X,
            cell_uniformity,
            abnormality_score
        ])
