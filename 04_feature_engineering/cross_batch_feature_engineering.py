"""Feature-selection helpers used in the development-set comparisons."""

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression


SEED = 42


class MIVIFSelector:
    """先按互信息排序，再迭代删除高 VIF 特征。"""

    def __init__(self, top=100, keep=20):
        self.top = top
        self.keep = keep
        self.idx = None

    def fit(self, X, y):
        # 先保留互信息最高的 top 个特征。
        mi = mutual_info_classif(X, y, random_state=SEED)
        idx = list(np.argsort(mi)[::-1][: self.top])
        # 每次删除 VIF 最大的特征，直到满足阈值或目标维数。
        while len(idx) > self.keep:
            Xs = X[:, idx]
            vifs = []
            for j in range(len(idx)):
                yj = Xs[:, j]
                others = np.delete(Xs, j, axis=1)
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    reg = LinearRegression().fit(others, yj)
                    r2 = reg.score(others, yj)
                vif = np.inf if r2 >= 0.999 else 1.0 / (1.0 - r2)
                vifs.append(vif)
            max_i = int(np.argmax(vifs))
            if vifs[max_i] <= 10.0:
                break
            idx.pop(max_i)
        if len(idx) > self.keep:
            sub_mi = mi[idx]
            idx = [idx[i] for i in np.argsort(sub_mi)[::-1][: self.keep]]
        self.idx = np.asarray(idx)
        return self

    def transform(self, X):
        return X[:, self.idx]


class OSC:
    """基于类别均值和正交投影的信号校正近似实现。"""

    def __init__(self, n_components=10):
        self.n_components = n_components

    def fit(self, X, y):
        # 保存训练均值，供 transform 使用。
        self.x_mean = X.mean(axis=0)
        Xc = X - self.x_mean
        yc = y - y.mean()
        self.w_orths = []
        self.p_orths = []
        # 逐次提取与类别方向正交的成分并移除。
        for _ in range(self.n_components):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                w = Xc.T @ yc
                w = w / (np.linalg.norm(w) + 1e-12)
                t = Xc @ w
                p = Xc.T @ t / (t @ t + 1e-12)
                w_orth = p - w * (w @ p) / (w @ w + 1e-12)
                t_orth = Xc @ w_orth
                p_orth = Xc.T @ t_orth / (t_orth @ t_orth + 1e-12)
                self.w_orths.append(w_orth)
                self.p_orths.append(p_orth)
                Xc = Xc - np.outer(t_orth, p_orth)
        return self

    def transform(self, X):
        Xc = X - self.x_mean
        for w_orth, p_orth in zip(self.w_orths, self.p_orths):
            t_orth = Xc @ w_orth
            Xc = Xc - np.outer(t_orth, p_orth)
        return Xc
