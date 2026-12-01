"""Reproduce the final 68-material cross-batch result.

Protocol:
- fixed batch-1 20D transform;
- stratified 54/14 split;
- fold-wise healthy CK baselines for training-set LOVO;
- nested 64-configuration RF search within the training set;
- out-of-fold probabilities retained for AUC reporting;
- final 54-material baseline for the independent test evaluation.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut, train_test_split


SEED = 42
TRAIN_SIZE = 54
TEST_SIZE = 14
CLASS_NAMES = ["敏感", "中耐", "耐盐"]
FINAL_PARAMETERS = {
    "n_estimators": 100,
    "max_depth": 5,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": "balanced",
}

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = (
    BASE_DIR
    / "01_source_data"
    / "common_41plus68"
    / "Raw456D_Fixed20D_特征导出_41plus68.xlsx"
)
CK_PATH = (
    BASE_DIR
    / "01_source_data"
    / "common_41plus68"
    / "CK_NaCl_最终特征汇总_41plus68.xlsx"
)
LABEL_PATH = BASE_DIR / "02_labels" / "第二批68品种_模型标签.csv"
TRANSFORM_PATH = (
    BASE_DIR
    / "07_final_results"
    / "batch1_41"
    / "fixed20d_transform_parameters_and_indices.npz"
)
RESULT_DIR = BASE_DIR / "07_final_results" / "batch2_68"
NESTED_DIR = RESULT_DIR / "nested_lovo"
TEST_DIR = RESULT_DIR / "independent_test"
BASELINE_DIR = RESULT_DIR / "baselines"
GRID_PATH = NESTED_DIR / "model_parameters.csv"
SPLIT_PATH = RESULT_DIR / "split_manifest_54_14.csv"
FEATURE_NAMES = [f"F{index:02d}" for index in range(1, 21)]


def normalize(frame: pd.DataFrame) -> None:
    frame["variety"] = frame["variety"].astype(str)
    frame["batch"] = frame["batch"].astype(str).str.lower()


class Fixed20DTransform:
    """Apply the frozen batch-1 transform stored in the NPZ artifact."""

    def __init__(self, path: Path) -> None:
        data = np.load(path, allow_pickle=False)
        self.texture_means = data["texture_scaler_means"]
        self.texture_scales = data["texture_scaler_scales"]
        self.diff_mean = data["diff_scaler_mean"]
        self.diff_scale = data["diff_scaler_scale"]
        self.ratio_mean = data["ratio_scaler_mean"]
        self.ratio_scale = data["ratio_scaler_scale"]
        self.texture_components = data["pca_texture_components"]
        self.texture_mean = data["pca_texture_mean"]
        self.spectral_components = data["pca_spectral_components"]
        self.spectral_mean = data["pca_spectral_mean"]
        self.projection = data["orthogonal_projection_W"]
        self.selected_primary = data["selected_primary_indices_0based"]
        self.selected_final_powers = data[
            "selected_final_polynomial_powers"
        ]

    def __call__(self, X_raw: np.ndarray) -> np.ndarray:
        texture_parts = []
        for attribute in range(5):
            start = attribute * 76
            stop = (attribute + 1) * 76
            texture_parts.append(
                (X_raw[:, start:stop] - self.texture_means[attribute])
                / self.texture_scales[attribute]
            )
        texture_scaled = np.hstack(texture_parts)
        diff_scaled = (X_raw[:, 380:418] - self.diff_mean) / self.diff_scale
        ratio_scaled = (
            X_raw[:, 418:456] - self.ratio_mean
        ) / self.ratio_scale
        spectral_scaled = np.hstack([diff_scaled, ratio_scaled])
        texture_scores = (
            texture_scaled - self.texture_mean
        ) @ self.texture_components.T
        spectral_scores = (
            spectral_scaled - self.spectral_mean
        ) @ self.spectral_components.T
        orthogonal = np.hstack(
            [
                texture_scores,
                spectral_scores - texture_scores @ self.projection,
            ]
        )
        primary = orthogonal[:, self.selected_primary]
        output = np.empty(
            (len(X_raw), len(self.selected_final_powers)),
            dtype=float,
        )
        for output_index, powers in enumerate(self.selected_final_powers):
            terms = np.flatnonzero(powers)
            if len(terms) == 1:
                output[:, output_index] = primary[:, terms[0]]
            elif len(terms) == 2:
                output[:, output_index] = (
                    primary[:, terms[0]] * primary[:, terms[1]]
                )
            else:
                raise ValueError(
                    "Expected main effect or two-way interaction, "
                    f"got powers={powers.tolist()}"
                )
        return output


def model_from_parameters(parameters: dict) -> RandomForestClassifier:
    """按固定随机种子创建随机森林分类器。"""
    return RandomForestClassifier(
        **parameters,
        random_state=SEED,
        n_jobs=1,
    )


def lovo_predictions(
    X: np.ndarray,
    y: np.ndarray,
    parameters: dict,
) -> np.ndarray:
    """用固定参数执行一次品种级 LOVO 预测。"""
    predictions = np.zeros(len(y), dtype=int)
    for train_index, test_index in LeaveOneOut().split(X):
        model = model_from_parameters(parameters)
        model.fit(X[train_index], y[train_index])
        predictions[test_index] = model.predict(X[test_index])
    return predictions


def features_for_baseline(
    day: pd.DataFrame,
    base_features: np.ndarray,
    ck_day: pd.DataFrame,
    nacl_day: pd.DataFrame,
    ck_columns: list[str],
    nacl_columns: list[str],
    sh_indices: list[int],
    baseline_ids: set[str],
    transform: Fixed20DTransform,
) -> np.ndarray:
    """只用指定的训练 CK 材料重建 SHTex，并应用固定 20D 变换。"""
    baseline = (
        ck_day.loc[sorted(baseline_ids), ck_columns]
        .to_numpy(dtype=float)
        .mean(axis=0)
    )
    raw_features = base_features.copy()
    for row_index, variety in enumerate(day["variety"]):
        raw_features[row_index, sh_indices] = np.abs(
            nacl_day.loc[variety, nacl_columns].to_numpy(dtype=float)
            - baseline
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return transform(raw_features)


def strict_nested_lovo(
    train_varieties: list[str],
    day: pd.DataFrame,
    base_features: np.ndarray,
    ck_day: pd.DataFrame,
    nacl_day: pd.DataFrame,
    ck_columns: list[str],
    nacl_columns: list[str],
    sh_indices: list[int],
    candidates: list[dict],
    transform: Fixed20DTransform,
) -> list[dict]:
    """Run nested LOVO with baselines rebuilt in every outer and inner fold."""
    index_by_variety = {
        variety: index for index, variety in enumerate(day["variety"])
    }
    outer_train_pool = set(train_varieties)
    base_candidates = [
        {
            key: value
            for key, value in candidate.items()
            if key != "n_estimators"
        }
        for candidate in candidates
        if candidate["n_estimators"] == 100
    ]

    def evaluate_outer(outer_variety: str) -> dict:
        outer_train_ids = outer_train_pool - {outer_variety}
        outer_X = features_for_baseline(
            day,
            base_features,
            ck_day,
            nacl_day,
            ck_columns,
            nacl_columns,
            sh_indices,
            outer_train_ids,
            transform,
        )
        outer_train_indices = [
            index_by_variety[variety]
            for variety in sorted(outer_train_ids)
        ]
        outer_test_index = index_by_variety[outer_variety]
        outer_train_y = day.iloc[outer_train_indices]["label"].to_numpy(int)

        inner_results = []
        for base in base_candidates:
            predictions_100 = {}
            predictions_300 = {}
            for inner_variety in sorted(outer_train_ids):
                inner_train_ids = outer_train_ids - {inner_variety}
                inner_X = features_for_baseline(
                    day,
                    base_features,
                    ck_day,
                    nacl_day,
                    ck_columns,
                    nacl_columns,
                    sh_indices,
                    inner_train_ids,
                    transform,
                )
                inner_train_indices = [
                    index_by_variety[variety]
                    for variety in sorted(inner_train_ids)
                ]
                inner_test_index = index_by_variety[inner_variety]
                inner_train_y = day.iloc[inner_train_indices]["label"].to_numpy(int)

                model = RandomForestClassifier(
                    n_estimators=100,
                    warm_start=True,
                    random_state=SEED,
                    n_jobs=1,
                    **base,
                )
                model.fit(inner_X[inner_train_indices], inner_train_y)
                predictions_100[inner_variety] = int(
                    model.predict(inner_X[[inner_test_index]])[0]
                )
                model.set_params(n_estimators=300)
                model.fit(inner_X[inner_train_indices], inner_train_y)
                predictions_300[inner_variety] = int(
                    model.predict(inner_X[[inner_test_index]])[0]
                )

            inner_truth = day[
                day["variety"].isin(outer_train_ids)
            ].set_index("variety")["label"]
            for n_estimators, predictions in (
                (100, predictions_100),
                (300, predictions_300),
            ):
                predicted = np.array(
                    [predictions[variety] for variety in sorted(predictions)],
                    dtype=int,
                )
                truth = inner_truth.loc[sorted(predictions)].to_numpy(int)
                inner_results.append(
                    {
                        "parameters": {
                            **base,
                            "n_estimators": n_estimators,
                        },
                        "accuracy": float(accuracy_score(truth, predicted)),
                        "macro_f1": float(
                            f1_score(truth, predicted, average="macro")
                        ),
                    }
                )

        inner_results.sort(
            key=lambda item: (
                -item["macro_f1"],
                -item["accuracy"],
                item["parameters"]["n_estimators"],
                999
                if item["parameters"]["max_depth"] is None
                else item["parameters"]["max_depth"],
                item["parameters"]["min_samples_leaf"],
                0
                if item["parameters"]["max_features"] is None
                else 1,
                0 if item["parameters"]["class_weight"] is None else 1,
            )
        )
        best = inner_results[0]
        model = model_from_parameters(best["parameters"])
        model.fit(outer_X[outer_train_indices], outer_train_y)
        probabilities = model.predict_proba(
            outer_X[[outer_test_index]]
        )[0]
        predicted_label = int(
            model.predict(outer_X[[outer_test_index]])[0]
        )
        return {
            "variety": outer_variety,
            "true_label": int(day.iloc[outer_test_index]["label"]),
            "predicted_label": predicted_label,
            "probabilities": probabilities.tolist(),
            "outer_features": outer_X,
            "outer_train_varieties": sorted(outer_train_ids),
            "model": model,
            "correct": int(
                int(day.iloc[outer_test_index]["label"]) == predicted_label
            ),
            "selected_parameters": best["parameters"],
            "inner_accuracy": best["accuracy"],
            "inner_macro_f1": best["macro_f1"],
        }

    results = Parallel(n_jobs=-1)(delayed(evaluate_outer)(variety) for variety in train_varieties)
    return sorted(results, key=lambda row: train_varieties.index(row["variety"]))


def score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    varieties: list[str],
) -> dict:
    errors = [
        {
            "variety": variety,
            "true_label": int(y_true[index]),
            "true_name": CLASS_NAMES[int(y_true[index])],
            "predicted_label": int(y_pred[index]),
            "predicted_name": CLASS_NAMES[int(y_pred[index])],
        }
        for index, variety in enumerate(varieties)
        if y_true[index] != y_pred[index]
    ]
    return {
        "n_correct": int((y_true == y_pred).sum()),
        "n_total": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1, 2]
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
        "errors": errors,
    }


def score_auc(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict:
    return {
        "macro_ovr": float(
            roc_auc_score(
                y_true,
                probabilities,
                labels=[0, 1, 2],
                multi_class="ovr",
                average="macro",
            )
        ),
        "salt_sensitive": float(
            roc_auc_score(
                (y_true == 0).astype(int),
                probabilities[:, 0],
            )
        ),
        "moderately_tolerant": float(
            roc_auc_score(
                (y_true == 1).astype(int),
                probabilities[:, 1],
            )
        ),
        "salt_tolerant": float(
            roc_auc_score(
                (y_true == 2).astype(int),
                probabilities[:, 2],
            )
        ),
    }


def main() -> None:
    """运行第二批嵌套 LOVO、独立测试和基线导出。"""
    raw = pd.read_excel(RAW_PATH, sheet_name="Raw456D")
    ck = pd.read_excel(CK_PATH, sheet_name="CK_raw")
    nacl = pd.read_excel(CK_PATH, sheet_name="NaCl_raw")
    labels = pd.read_csv(LABEL_PATH)
    for frame in (raw, ck, nacl):
        normalize(frame)
    labels["variety"] = labels["variety"].astype(str)

    # 特征表除元数据外的 456 列均为模型输入。
    features = [
        column
        for column in raw.columns
        if column not in ("variety", "batch", "label", "label_name")
    ]
    sh_columns = [
        column for column in features if column.startswith("SHtex_")
    ]
    sh_indices = [features.index(column) for column in sh_columns]
    ck_columns = [
        column for column in ck.columns if column.startswith("CKtex_")
    ]
    nacl_columns = [
        column for column in nacl.columns if column.startswith("NaCltex_")
    ]

    # 第一批只用于读取冻结变换；第二批用于当前评价。
    old = raw[raw["batch"] == "old"].copy()
    day = raw[raw["batch"] == "day14"].copy()
    if len(old) != 41 or len(day) != 68:
        raise ValueError(
            f"Expected 41 batch-1 and 68 batch-2 rows, got "
            f"{len(old)} and {len(day)}"
        )
    label_lookup = labels.set_index("variety")
    if set(day["variety"]) != set(labels["variety"]):
        raise ValueError("68-material feature and label identifiers differ")
    day = day.sort_values("variety").reset_index(drop=True)
    day["label"] = [
        int(label_lookup.loc[variety, "class_label"])
        for variety in day["variety"]
    ]

    # 使用固定 54/14 划分，并保持特征表、标签和划分的品种顺序一致。
    split_table = pd.read_csv(SPLIT_PATH)
    if (
        len(split_table) != len(day)
        or set(split_table["variety"]) != set(day["variety"])
    ):
        raise ValueError("Frozen split and feature identifiers differ")
    day = (
        day.set_index("variety")
        .loc[split_table["variety"]]
        .reset_index()
    )
    split_mask = split_table["role"].to_numpy() == "train"
    train = day.loc[split_mask].reset_index(drop=True)
    test = day.loc[~split_mask].reset_index(drop=True)
    train_ids = set(train["variety"])

    train_mask = day["variety"].isin(train_ids).to_numpy()
    y_train = day.loc[train_mask, "label"].to_numpy(int)
    y_test = day.loc[~train_mask, "label"].to_numpy(int)
    ck_day = ck[ck["batch"] == "day14"].copy().set_index("variety")
    nacl_day = nacl[nacl["batch"] == "day14"].copy().set_index("variety")
    base_features = day[features].to_numpy(float).copy()
    transform = Fixed20DTransform(TRANSFORM_PATH)
    train_varieties = train["variety"].tolist()

    # 64 组 RF 参数，与论文方法中的网格一致。
    candidates = []
    for n_estimators in (100, 300):
        for max_depth in (5, 7, 10, None):
            for min_samples_leaf in (1, 2):
                for max_features in ("sqrt", None):
                    for class_weight in (None, "balanced"):
                        candidates.append(
                            {
                                "n_estimators": n_estimators,
                                "max_depth": max_depth,
                                "min_samples_leaf": min_samples_leaf,
                                "max_features": max_features,
                                "class_weight": class_weight,
                            }
                        )

    # 外层 LOVO 按折重建基线，内层 LOVO 负责参数选择。
    strict_results = strict_nested_lovo(
        train_varieties,
        day,
        base_features,
        ck_day,
        nacl_day,
        ck_columns,
        nacl_columns,
        sh_indices,
        candidates,
        transform,
    )
    tuned_lovo = np.array(
        [result["predicted_label"] for result in strict_results],
        dtype=int,
    )
    tuned_train_probabilities = np.array(
        [result["probabilities"] for result in strict_results],
        dtype=float,
    )
    tuned_train_metrics = score_predictions(
        y_train,
        tuned_lovo,
        train["variety"].tolist(),
    )
    tuned_train_metrics["auc"] = score_auc(
        y_train,
        tuned_train_probabilities,
    )

    # 独立测试模型使用完整的 54 份训练 CK 基线。
    final_X = features_for_baseline(
        day,
        base_features,
        ck_day,
        nacl_day,
        ck_columns,
        nacl_columns,
        sh_indices,
        train_ids,
        transform,
    )
    final_model = model_from_parameters(FINAL_PARAMETERS)
    final_model.fit(final_X[train_mask], y_train)
    tuned_test_probabilities = final_model.predict_proba(
        final_X[~train_mask]
    )
    tuned_test = np.argmax(
        tuned_test_probabilities,
        axis=1,
    ).astype(int)
    tuned_test_metrics = score_predictions(
        y_test,
        tuned_test,
        test["variety"].tolist(),
    )
    tuned_test_metrics["auc"] = score_auc(
        y_test,
        tuned_test_probabilities,
    )

    # 分别保存嵌套验证、独立测试和基线结果。
    for directory in (RESULT_DIR, NESTED_DIR, TEST_DIR, BASELINE_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                **result["selected_parameters"],
                "outer_variety": result["variety"],
                "inner_accuracy": result["inner_accuracy"],
                "inner_macro_f1": result["inner_macro_f1"],
                "outer_correct": result["correct"],
            }
            for result in strict_results
        ]
    ).to_csv(GRID_PATH, index=False, encoding="utf-8-sig")

    split_manifest = day[["variety", "label"]].copy()
    split_manifest["role"] = np.where(train_mask, "train", "test")
    split_manifest.to_csv(SPLIT_PATH, index=False, encoding="utf-8-sig")

    train_variety_index = {
        variety: index for index, variety in enumerate(day["variety"])
    }
    nested_feature_parts = []
    nested_baseline_parts = []
    nested_prediction_rows = []
    nested_models = {}
    # 保存每个外层折的 20D 特征、训练基线、预测和拟合模型。
    for result in strict_results:
        fold = result["variety"]
        selected_indices = [
            train_variety_index[variety] for variety in train_varieties
        ]
        feature_frame = pd.DataFrame(
            result["outer_features"][selected_indices],
            columns=FEATURE_NAMES,
        )
        feature_frame.insert(0, "variety", train_varieties)
        feature_frame.insert(
            0,
            "role",
            [
                "outer_test" if variety == fold else "outer_train"
                for variety in train_varieties
            ],
        )
        feature_frame.insert(0, "fold", fold)
        nested_feature_parts.append(feature_frame)
        baseline_ids = result["outer_train_varieties"]
        baseline = (
            ck_day.loc[baseline_ids, ck_columns]
            .to_numpy(dtype=float)
            .mean(axis=0)
        )
        nested_baseline_parts.append(
            pd.DataFrame(
                {
                    "fold": fold,
                    "ck_accessions": len(baseline_ids),
                    "feature": ck_columns,
                    "value": baseline,
                }
            )
        )
        nested_prediction_rows.append(
            {
                "variety": fold,
                "true_label": result["true_label"],
                "true_name": CLASS_NAMES[result["true_label"]],
                "predicted_label": result["predicted_label"],
                "predicted_name": CLASS_NAMES[result["predicted_label"]],
                "selected_parameters": json.dumps(
                    result["selected_parameters"], ensure_ascii=False
                ),
                "inner_accuracy": result["inner_accuracy"],
                "inner_macro_f1": result["inner_macro_f1"],
                "correct": bool(result["correct"]),
            }
        )
        nested_models[fold] = result["model"]

    pd.concat(nested_feature_parts, ignore_index=True).to_csv(
        NESTED_DIR / "features_20d.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat(nested_baseline_parts, ignore_index=True).to_csv(
        BASELINE_DIR / "nested_lovo_outer_ck_baselines.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(nested_prediction_rows).to_csv(
        NESTED_DIR / "predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dump(
        {"feature_names": FEATURE_NAMES, "models_by_outer_fold": nested_models},
        NESTED_DIR / "model.joblib",
        compress=3,
    )
    (NESTED_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "evaluation": "nested_lovo",
                "feature_columns": FEATURE_NAMES,
                "outer_folds": len(train_varieties),
                "outer_training_accessions": 53,
                "inner_training_accessions": 52,
                "metrics": tuned_train_metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (NESTED_DIR / "classification_report.txt").write_text(
        classification_report(
            y_train,
            tuned_lovo,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0,
        ),
        encoding="utf-8",
    )

    # 独立测试特征包含全部 68 份材料，并用 role 区分训练和测试。
    independent_features = pd.DataFrame(final_X, columns=FEATURE_NAMES)
    independent_features.insert(0, "variety", day["variety"])
    independent_features.insert(
        0, "role", np.where(train_mask, "train", "test")
    )
    independent_features.insert(0, "fold", "independent_test")
    independent_features.to_csv(
        TEST_DIR / "features_20d.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dump(
        {"feature_names": FEATURE_NAMES, "model": final_model},
        TEST_DIR / "model.joblib",
        compress=3,
    )
    test_parameters = {
        **FINAL_PARAMETERS,
        "random_state": SEED,
        "n_jobs": 1,
    }
    (TEST_DIR / "model_parameters.json").write_text(
        json.dumps(test_parameters, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (TEST_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "evaluation": "independent_test",
                "feature_columns": FEATURE_NAMES,
                "model_parameters": test_parameters,
                "test_class_counts": {
                    name: int((y_test == index).sum())
                    for index, name in enumerate(CLASS_NAMES)
                },
                "metrics": tuned_test_metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    test_prediction_rows = pd.DataFrame(
        {
            "variety": test["variety"],
            "true_label": y_test,
            "true_name": [CLASS_NAMES[index] for index in y_test],
            "predicted_label": tuned_test,
            "predicted_name": [
                CLASS_NAMES[index] for index in tuned_test
            ],
            "probability_sensitive": tuned_test_probabilities[:, 0],
            "probability_moderately_tolerant": tuned_test_probabilities[:, 1],
            "probability_salt_tolerant": tuned_test_probabilities[:, 2],
            "correct": y_test == tuned_test,
        }
    )
    test_prediction_rows.to_csv(
        TEST_DIR / "predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (TEST_DIR / "classification_report.txt").write_text(
        classification_report(
            y_test,
            tuned_test,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0,
        ),
        encoding="utf-8",
    )
    # 保存独立测试所用的 54 份训练 CK 平均基线。
    pd.DataFrame(
        {
            "feature": ck_columns,
            "value": (
                ck_day.loc[sorted(train_ids), ck_columns]
                .to_numpy(dtype=float)
                .mean(axis=0)
            ),
        }
    ).to_csv(
        BASELINE_DIR / "independent_test_ck_baseline.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "Training LOVO: "
        f"{tuned_train_metrics['n_correct']}/{tuned_train_metrics['n_total']}, "
        f"ACC={tuned_train_metrics['accuracy']:.6f}, "
        f"macro-F1={tuned_train_metrics['macro_f1']:.6f}"
    )
    print(
        "Independent test: "
        f"{tuned_test_metrics['n_correct']}/{tuned_test_metrics['n_total']}, "
        f"ACC={tuned_test_metrics['accuracy']:.6f}, "
        f"macro-F1={tuned_test_metrics['macro_f1']:.6f}"
    )


if __name__ == "__main__":
    main()
