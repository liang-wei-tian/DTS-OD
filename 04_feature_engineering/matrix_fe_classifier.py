"""6 feature representations x 9 classifiers (incl. deep models), LOVO.

This script corresponds to the development-set accuracy and macro-F1 matrix
in Table 1. Model and comparator parameters are defined in Tables S2A/S2B.
The Fixed20D row reproduces the reported development-set model comparison.

Feature representations are built exactly as in the paper:
  Raw456D, PCA-20D, MI+VIF-20D, OSC, DenoisingAE-20D, Fixed20D.
Classifiers: LDA, LR, SVM(RBF), KNN, GB, RF, MLP, 1D-CNN, Transformer.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from cross_batch_feature_engineering import MIVIFSelector, OSC
from neural_features import neural_features


BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
RESULTS = os.path.join(BASE, "results")
OUT_JSON = os.path.join(RESULTS, "fe_classifier_matrix.json")
OUT_ACC = os.path.join(RESULTS, "fe_classifier_matrix_accuracy.csv")
OUT_F1 = os.path.join(RESULTS, "fe_classifier_matrix_f1.csv")
SEED = 42

FEATURE_ORDER = [
    "Raw456D",
    "PCA-20D",
    "MI+VIF-20D",
    "OSC",
    "DenoisingAE-20D",
    "Fixed20D",
]
CLASSIFIER_ORDER = [
    "LDA",
    "LR",
    "SVM(RBF)",
    "KNN",
    "GB",
    "RF",
    "MLP",
    "1D-CNN",
    "Transformer",
]


class CNN1D(nn.Module):
    def __init__(self, in_dim, n_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(32, n_classes)

    def forward(self, x):
        z = self.features(x.unsqueeze(1)).squeeze(-1)
        return self.fc(z)


class TransformerClf(nn.Module):
    def __init__(self, in_dim, n_classes=3, seq_len=32, d_model=16):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.proj = nn.Linear(in_dim, seq_len * d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x):
        z = self.proj(x).view(-1, self.seq_len, self.d_model)
        z = self.encoder(z)
        return self.fc(z.mean(dim=1))


def sklearn_factory(name):
    """返回指定 sklearn 分类器及其固定参数。"""
    if name == "LDA":
        return lambda: LinearDiscriminantAnalysis()
    if name == "LR":
        return lambda: LogisticRegression(C=0.5, max_iter=5000, random_state=SEED)
    if name == "SVM(RBF)":
        return lambda: SVC(kernel="rbf", C=1.0, probability=True, random_state=SEED)
    if name == "KNN":
        return lambda: KNeighborsClassifier(n_neighbors=5)
    if name == "GB":
        return lambda: GradientBoostingClassifier(
            n_estimators=100, max_depth=3, random_state=SEED
        )
    if name == "RF":
        return lambda: RandomForestClassifier(
            n_estimators=100, max_depth=7, min_samples_leaf=1, random_state=SEED
        )
    if name == "MLP":
        return lambda: MLPClassifier(
            hidden_layer_sizes=(32, 16), max_iter=1000, random_state=SEED
        )
    raise ValueError(name)


def lovo_sklearn(name, X, y):
    """对 sklearn 分类器执行品种级 LOVO。"""
    preds = np.zeros(len(y), dtype=int)
    factory = sklearn_factory(name)
    for tr, te in LeaveOneOut().split(X):
        clf = factory()
        clf.fit(X[tr], y[tr])
        preds[te] = clf.predict(X[te])[0]
    return accuracy_score(y, preds), f1_score(y, preds, average="macro")


def lovo_torch(name, X, y):
    """对 PyTorch 分类器执行品种级 LOVO。"""
    preds = np.zeros(len(y), dtype=int)
    epochs = 150
    lr = 1e-2 if name == "1D-CNN" else 1e-3
    for tr, te in LeaveOneOut().split(X):
        torch.manual_seed(SEED)
        model = CNN1D(X.shape[1]) if name == "1D-CNN" else TransformerClf(X.shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        xtr = torch.tensor(X[tr], dtype=torch.float32)
        ytr = torch.tensor(y[tr], dtype=torch.long)
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = loss_fn(model(xtr), ytr)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            preds[te] = int(
                model(torch.tensor(X[te], dtype=torch.float32)).argmax(1).item()
            )
    return accuracy_score(y, preds), f1_score(y, preds, average="macro")


def build_features():
    """构建论文比较使用的 6 种特征表示。"""
    from sklearn.preprocessing import StandardScaler

    X_raw0 = np.load(os.path.join(DATA, "features_all.npy"))
    X_fixed = np.load(os.path.join(DATA, "X_final_20d.npy"))
    y = np.load(os.path.join(DATA, "labels_41.npy"))
    X_raw = StandardScaler().fit_transform(X_raw0)
    # Fixed20D 直接使用冻结后的 20D 特征，不再重复缩放。
    feats = {
        "Raw456D": X_raw,
        "PCA-20D": PCA(n_components=20, random_state=SEED).fit_transform(X_raw),
        "MI+VIF-20D": MIVIFSelector(top=100, keep=20)
        .fit(X_raw, y)
        .transform(X_raw),
        "OSC": OSC(n_components=10).fit(X_raw, y).transform(X_raw),
        "DenoisingAE-20D": neural_features(X_raw, y, mode="dae", epochs=200),
        "Fixed20D": X_fixed,
    }
    return feats, y


def save_matrix(acc, f1):
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"accuracy": acc, "f1_macro": f1}, f, ensure_ascii=False, indent=2)
    a = pd.DataFrame(acc).T.reindex(index=FEATURE_ORDER, columns=CLASSIFIER_ORDER)
    m = pd.DataFrame(f1).T.reindex(index=FEATURE_ORDER, columns=CLASSIFIER_ORDER)
    a.to_csv(OUT_ACC, encoding="utf-8-sig")
    m.to_csv(OUT_F1, encoding="utf-8-sig")


def main(validate=False):
    """运行 6 种特征表示 × 9 种分类器矩阵。"""
    os.makedirs(RESULTS, exist_ok=True)
    feats, y = build_features()
    acc, f1 = {}, {}

    if validate:
        X = feats["Fixed20D"]
        print("validation: Fixed20D x 9 classifiers")
        for clf in CLASSIFIER_ORDER:
            a, m = lovo_torch(clf, X, y) if clf in ("1D-CNN", "Transformer") else lovo_sklearn(clf, X, y)
            print(f"  {clf:12s} acc={a:.4f} f1={m:.4f}")
        return

    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, encoding="utf-8") as f:
            prev = json.load(f)
        acc = prev.get("accuracy", {})
        f1 = prev.get("f1_macro", {})

    total = len(FEATURE_ORDER) * len(CLASSIFIER_ORDER)
    done = 0
    for feat in FEATURE_ORDER:
        X = feats[feat]
        acc.setdefault(feat, {})
        f1.setdefault(feat, {})
        for clf in CLASSIFIER_ORDER:
            done += 1
            if clf in acc[feat]:
                print(f"[{done}/{total}] skip {feat} x {clf}", flush=True)
                continue
            t0 = time.time()
            if clf in ("1D-CNN", "Transformer"):
                a, m = lovo_torch(clf, X, y)
            else:
                a, m = lovo_sklearn(clf, X, y)
            acc[feat][clf] = float(a)
            f1[feat][clf] = float(m)
            save_matrix(acc, f1)
            print(
                f"[{done}/{total}] {feat} x {clf}: acc={a:.4f} f1={m:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    main(validate=args.validate)
