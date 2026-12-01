"""Analyze error-structure changes across the feature-engineering ablations."""

import json
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import PolynomialFeatures


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULT_DIR = os.path.join(BASE_DIR, "results")
SEED = 42

CLASS_NAMES = ["Sensitive", "Moderate", "Tolerant"]


def loo_pred(X, y):
    pred = np.zeros(len(y), dtype=int)
    for tr, te in LeaveOneOut().split(X):
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=7,
            min_samples_leaf=1,
            random_state=SEED,
        )
        rf.fit(X[tr], y[tr])
        pred[te] = rf.predict(X[te])
    return pred


def mi_poly(X, y, k1, k2):
    """先筛选一次 MI，再对交互特征池筛选一次。"""
    mi1 = mutual_info_classif(X, y, random_state=SEED)
    Xa = X[:, np.argsort(mi1)[::-1][:k1]]
    poly = PolynomialFeatures(2, interaction_only=True, include_bias=False)
    Xb = poly.fit_transform(Xa)
    mi2 = mutual_info_classif(Xb, y, random_state=SEED)
    return Xb[:, np.argsort(mi2)[::-1][:k2]]


def error_summary(y_true, y_pred, varieties):
    """统计准确率、错误方向、Recall 和混淆矩阵。"""
    acc = float((y_true == y_pred).mean())
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    cm = confusion_matrix(y_true, y_pred).tolist()
    errors = [
        {
            "variety": str(varieties[i]),
            "true": int(y_true[i]),
            "pred": int(y_pred[i]),
            "direction": f"{CLASS_NAMES[y_true[i]]}->{CLASS_NAMES[y_pred[i]]}",
            "grade_gap": int(abs(int(y_pred[i]) - int(y_true[i]))),
        }
        for i in range(len(y_true))
        if y_true[i] != y_pred[i]
    ]
    directions = {}
    for e in errors:
        key = f"{e['true']}->{e['pred']}"
        directions[key] = directions.get(key, 0) + 1
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True
    )
    recall = {
        name: float(report[name]["recall"]) for name in CLASS_NAMES
    }
    precision = {
        name: float(report[name]["precision"]) for name in CLASS_NAMES
    }
    return {
        "accuracy": acc,
        "correct": int((y_true == y_pred).sum()),
        "total": len(y_true),
        "f1_macro": f1,
        "errors": errors,
        "n_errors": len(errors),
        "cross_grade": sum(1 for e in errors if e["grade_gap"] == 2),
        "directions": directions,
        "recall": recall,
        "precision": precision,
        "confusion_matrix": cm,
    }


def main():
    X_all = np.load(os.path.join(DATA_DIR, "features_all.npy"))
    y = np.load(os.path.join(DATA_DIR, "labels_41.npy"))
    varieties = np.load(os.path.join(DATA_DIR, "varieties.npy"), allow_pickle=True)

    # 前 380D 为纹理，后 76D 为光谱图像特征。
    X_tex = X_all[:, :380]
    X_spec = X_all[:, 380:]
    with np.errstate(over="ignore", invalid="ignore"):
        X_tp = PCA(n_components=32).fit(X_tex).transform(X_tex)
        X_sp = PCA(n_components=16).fit(X_spec).transform(X_spec)
        W = np.linalg.lstsq(X_tp, X_sp, rcond=None)[0]
        X_so = X_sp - X_tp @ W
    X_orth = np.hstack([X_tp, X_so])

    mi_linear = mutual_info_classif(X_orth, y, random_state=SEED)
    # 每个键对应 Table 2 中的一种消融表示。
    ablations = {
        "完整模型": mi_poly(X_orth, y, 40, 20),
        "-交互项": X_orth[:, np.argsort(mi_linear)[::-1][:20]],
        "-纹理": mi_poly(X_sp, y, 16, 20),
        "-PCA": mi_poly(X_tex, y, 64, 20),
        "-正交解耦": mi_poly(np.hstack([X_tp, X_sp]), y, 40, 20),
        "-光谱": mi_poly(X_tp, y, 32, 20),
    }

    output = {}
    for name, X in ablations.items():
        pred = loo_pred(X, y)
        output[name] = error_summary(y, pred, varieties)
        print("\n" + name)
        print("acc", output[name]["accuracy"], "f1", output[name]["f1_macro"])
        print("errors", output[name]["n_errors"], "cross", output[name]["cross_grade"])
        print("directions", output[name]["directions"])
        print("recall", output[name]["recall"])
        print("confusion", output[name]["confusion_matrix"])
        print("error varieties", [e["variety"] for e in output[name]["errors"]])

    with open(
        os.path.join(RESULT_DIR, "ablation_error_analysis.json"), "w"
    ) as f:
        json.dump(output, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
