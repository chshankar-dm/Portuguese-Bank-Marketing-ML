"""Leakage-free feature engineering for the PRCP-1000 Portuguese Bank Marketing project."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

UNKNOWN_COLUMNS = ["job", "marital", "education", "default", "housing", "loan"]
REDUNDANT_MACRO = ["emp.var.rate", "nr.employed"]      # |r| > 0.90 with euribor3m
AGE_BINS = [0, 24, 34, 44, 54, 64, 120]
AGE_LABELS = ["<=24", "25-34", "35-44", "45-54", "55-64", "65+"]


class BankFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create pre-call features from customer / campaign columns only (never uses the target)."""

    def __init__(self, add_engineered=True, drop_redundant_macro=False, campaign_cap_quantile=0.99):
        self.add_engineered = add_engineered
        self.drop_redundant_macro = drop_redundant_macro
        self.campaign_cap_quantile = campaign_cap_quantile

    def fit(self, X, y=None):
        # the only statistic learned from data: cap for 'campaign' (from the training data only)
        self.campaign_cap_ = float(np.ceil(pd.Series(X["campaign"]).quantile(self.campaign_cap_quantile)))
        self.feature_names_out_ = np.asarray(self.transform(X.head(5)).columns, dtype=object)
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def transform(self, X):
        X_out = X.copy()
        if self.add_engineered:
            contacted = X_out["pdays"] != 999
            X_out["previously_contacted"] = contacted.astype(int)
            X_out["pdays"] = np.where(contacted, X_out["pdays"], 0)      # 999 code -> 0 plus explicit flag
            X_out["campaign_capped"] = X_out["campaign"].clip(upper=self.campaign_cap_)
            X_out = X_out.drop(columns=["campaign"])
            X_out["age_group"] = pd.cut(X_out["age"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
            X_out["n_unknown"] = (X[UNKNOWN_COLUMNS] == "unknown").sum(axis=1).astype(int)
        if self.drop_redundant_macro:
            X_out = X_out.drop(columns=REDUNDANT_MACRO)
        return X_out
