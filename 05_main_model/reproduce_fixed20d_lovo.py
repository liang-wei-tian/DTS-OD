"""Reproduce the official fixed20D RF-LOVO result."""

import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUBMISSION_DIR = os.path.dirname(BASE_DIR)
FEATURE_PATH = os.path.join(
    SUBMISSION_DIR,
    "04_feature_engineering",
    "data",
    "X_final_20d.npy",
)
FEATURE_CSV = os.path.join(
    SUBMISSION_DIR, "04_feature_engineering", "batch1_raw456D_features_and_labels.csv"
)
LABEL_CSV = os.path.join(
    SUBMISSION_DIR, "02_labels", "第一批41品种D值与耐盐等级.csv"
)
RESULT_DIR = os.path.join(SUBMISSION_DIR, "07_final_results", "batch1_41")
SEED = 42


def main():
    # 读取固定 20D 特征，并按特征表行顺序匹配标签。
    X = np.load(FEATURE_PATH)
    with open(FEATURE_CSV, encoding="utf-8-sig", newline="") as handle:
        import csv

        feature_order = [row["variety"] for row in csv.DictReader(handle)]
    with open(LABEL_CSV, encoding="utf-8-sig", newline="") as handle:
        import csv

        label_rows = list(csv.DictReader(handle))
    label_lookup = {
        row["品种"]: {"敏感": 0, "中耐": 1, "高耐": 2, "耐盐": 2}[row["耐盐等级"]]
        for row in label_rows
    }
    y = np.array([label_lookup[variety] for variety in feature_order], dtype=int)

    # 每折留出一个完整品种，避免同一品种跨训练集和测试集。
    pred = np.zeros(len(y), dtype=int)
    proba = np.zeros((len(y), 3))
    for tr, te in LeaveOneOut().split(X):
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=7,
            min_samples_leaf=1,
            random_state=SEED,
        )
        clf.fit(X[tr], y[tr])
        proba[te] = clf.predict_proba(X[te])
        pred[te] = clf.predict(X[te])

    # 汇总论文报告的主指标和分类结果。
    report = {
        "n_varieties": int(len(y)),
        "n_correct": int((pred == y).sum()),
        "accuracy": float((pred == y).mean()),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "macro_auc": float(roc_auc_score(y, proba, multi_class="ovr", average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "matthews_corrcoef": float(matthews_corrcoef(y, pred)),
        "cohen_kappa": float(cohen_kappa_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "classification_report": classification_report(
            y, pred, target_names=["Sensitive", "Moderate", "Tolerant"], output_dict=True
        ),
        "model": {
            "RandomForestClassifier": {
                "n_estimators": 100,
                "max_depth": 7,
                "min_samples_leaf": 1,
                "random_state": SEED,
            }
        },
        "validation": "LOVO",
        "data_files": [
            "04_feature_engineering/data/X_final_20d.npy",
            "02_labels/第一批41品种D值与耐盐等级.csv",
        ],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    with open(os.path.join(RESULT_DIR, "reproduce_fixed20d_lovo.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
