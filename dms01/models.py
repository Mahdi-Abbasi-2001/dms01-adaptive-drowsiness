"""LightGBM ensembles (bootstrap over streams) with a predictive spread."""
import lightgbm as lgb
import numpy as np

LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  n_jobs=8, verbose=-1)


class Ensemble:
    def __init__(self, k=5, stride=3, params=None):
        self.k, self.stride = k, stride
        self.params = dict(LGB_PARAMS, **(params or {}))
        self.models, self.cols = [], None

    def fit(self, X, y, groups, seed=0):
        """X: DataFrame, y: 0/1 array (NaN rows dropped), groups: stream ids."""
        keep = ~np.isnan(y)
        keep[np.arange(len(keep)) % self.stride != 0] = False
        X, y, groups = X[keep], y[keep].astype(int), np.asarray(groups)[keep]
        self.cols = list(X.columns)
        ug = np.unique(groups)
        rng = np.random.default_rng(seed)
        self.models = []
        for i in range(self.k):
            if self.k == 1:
                m = np.ones(len(y), bool)
            else:  # bootstrap over whole streams keeps temporal blocks intact
                pick = rng.choice(ug, size=len(ug), replace=True)
                cnt = dict(zip(*np.unique(pick, return_counts=True)))
                w = np.array([cnt.get(g, 0) for g in groups], float)
                m = w > 0
            clf = lgb.LGBMClassifier(random_state=seed * 100 + i, **self.params)
            sw = None if self.k == 1 else w[m]
            clf.fit(X[m], y[m], sample_weight=sw)
            self.models.append(clf)
        return self

    def predict(self, X):
        P = np.stack([m.predict_proba(X[self.cols])[:, 1] for m in self.models])
        return P.mean(0), P.std(0)

    def importance(self):
        imp = np.mean([m.booster_.feature_importance('gain') for m in self.models], 0)
        return dict(sorted(zip(self.cols, imp), key=lambda kv: -kv[1]))
