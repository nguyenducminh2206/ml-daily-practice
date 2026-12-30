"""feature_importances(tree, n_features) -> (d,) for a fitted ex1 TreeClassifier (or ex3 regressor).
Sum over internal nodes of n_node*imp_node - n_left*imp_left - n_right*imp_right per feature, then normalize to sum 1.
"""
import numpy as np


def feature_importances(tree, n_features):
    raise NotImplementedError
