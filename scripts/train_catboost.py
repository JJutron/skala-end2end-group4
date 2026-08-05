"""정제된 Adult 데이터로 CatBoost 분류 Pipeline을 학습하고 평가한다.

CatBoost = Gradient Boosting 알고리즘으로, 특히 범주형 변수(categorical feature)
처리에 강점이 있다.

입력 파일:
    ``data/processed/adult_cleaned_dropna.csv``
    (결측 행 삭제가 끝난 정제 데이터 — 원본 raw/adult.csv를 다시 정제하지 않는다).
모델 구성:
    ``sklearn.pipeline.Pipeline`` = 전처리(ColumnTransformer: 수치형 StandardScaler,
    범주형 passthrough) + CatBoostClassifier. 저장되는 모델 파일은 전처리를 포함한
    Pipeline 전체이므로, 추론 시 별도로 스케일링을 다시 구현할 필요가 없다.
    config 파일에서 RUN_PARAM_SEARCH = True/False를 지정하여 RandomizedSearchCV 기반 최적 파라미터 탐색이 가능하다.
실행 방법:
    저장소 루트에서 ``python scripts/train_catboost.py``
    (먼저 ``python scripts/adult_missing_value_analysis.py``로 정제 데이터를 생성해야 한다.)
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from end2end_group4 import config  # noqa: E402

def load_cleaned_data() -> pd.DataFrame:
    """결측 행 삭제가 끝난 정제 데이터를 읽는다."""
    if not config.CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"정제 데이터가 없습니다: {config.CLEANED_DATA_PATH}\n"
            "먼저 python scripts/adult_missing_value_analysis.py 를 실행하세요."
        )
    return pd.read_csv(config.CLEANED_DATA_PATH)


def build_pipeline() -> tuple[Pipeline, list[int]]:
    """수치형 스케일링 + 범주형 통과로 구성한 전처리와 CatBoost를 Pipeline으로 묶는다."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), config.NUMERIC_COLUMNS),
            ("categorical", "passthrough", config.CATEGORICAL_COLUMNS),
        ]
    )

    # ColumnTransformer 출력은 [수치형(스케일링) | 범주형(원본 그대로)] 순서로
    # 고정되므로, 범주형 컬럼의 위치를 미리 계산해 CatBoost에 전달할 수 있다.
    cat_feature_indices = list(
        range(
            len(config.NUMERIC_COLUMNS),
            len(config.NUMERIC_COLUMNS) + len(config.CATEGORICAL_COLUMNS),
        )
    )

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=config.RANDOM_STATE,
        verbose=False, 
        allow_writing_files=False,
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    return pipeline, cat_feature_indices

def search_best_params(pipeline, X_train, y_train, cat_feature_indices,):
    """CatBoost의 최적 파라미터를 탐색한다."""

    param_distributions = {
        "model__iterations": [300, 500, 700],
        "model__depth": [2, 3, 4, 6, 8],
        "model__learning_rate": [0.05, 0.1, 0.15],
        "model__l2_leaf_reg": [1, 2, 3, 5, 7],
        "model__random_strength": [0, 1, 3],
        "model__bagging_temperature": [1, 3, 5, 7],
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=30,
        scoring="roc_auc",
        cv=cv,
        refit=True,
        random_state=config.RANDOM_STATE,
        n_jobs=1,
        verbose=1,
    )

    print("\nCatBoost 파라미터 탐색 시작...")
    search.fit(
        X_train,
        y_train,
        model__cat_features=cat_feature_indices,
    )

    print("\n파라미터 탐색 완료")
    print("Best ROC-AUC:", round(search.best_score_, 4))
    print("Best parameters:")

    for name, value in search.best_params_.items():
        print(f"  {name}: {value}")

    return search


def main():
    df = load_cleaned_data()
    print("데이터 크기:", df.shape)
    print("\n타깃 분포:")
    print(df[config.TARGET_COLUMN].value_counts(dropna=False))

    # <=50K → 0 / >50K → 1
    y = df[config.TARGET_COLUMN].eq(">50K").astype(int)
    X = df[config.NUMERIC_COLUMNS + config.CATEGORICAL_COLUMNS].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_STATE, stratify=y
    )

    pipeline, cat_feature_indices = build_pipeline()

    # RUN_PARAM_SEARCH = True 인 경우 학습 파라미터 탐색 진행
    if config.RUN_PARAM_SEARCH:
        search = search_best_params(
            pipeline,
            X_train,
            y_train,
            cat_feature_indices,
        )
        
        pipeline = search.best_estimator_
        best_params = search.best_params_
        best_params_result = {"best_cv_roc_auc": round(float(search.best_score_), 4),
                              "best_params": search.best_params_,
                              }
        # 최적 파라미터 저장
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        config.MODEL_BEST_PARAMS_PATH.write_text(
            json.dumps(
                best_params_result,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print("최적 파라미터 저장 완료:", config.MODEL_BEST_PARAMS_PATH)

    else:
        # 저장된 파라미터 불러오기
        if not config.MODEL_BEST_PARAMS_PATH.exists():
            raise FileNotFoundError("저장된 파라미터 파일이 없습니다: "
                f"{config.MODEL_BEST_PARAMS_PATH}\n"
                "RUN_PARAM_SEARCH = True로 먼저 실행하세요."
            )
        saved_result = json.loads(config.MODEL_BEST_PARAMS_PATH.read_text(encoding="utf-8"))
        best_params = saved_result["best_params"]
        pipeline.set_params(**best_params)
        pipeline.fit(X_train,
                     y_train,
                     model__cat_features=cat_feature_indices)
        
    predictions = pipeline.predict(X_test).astype(int).ravel()
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)

    print("\n[평가 지표]")
    print(f"정확도(Accuracy): {accuracy:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    
    catboost_model = pipeline.named_steps["model"]
    feature_names = config.NUMERIC_COLUMNS + config.CATEGORICAL_COLUMNS
    feature_importance = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": catboost_model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # 결과 시각화
    visualize_results(
        y_test=y_test,
        predictions=predictions,
        probabilities=probabilities,
        feature_importance=feature_importance,
        roc_auc=roc_auc,
    )

    # 전처리를 포함한 Pipeline 전체를 저장한다.
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODEL_PATH)
    print(f"\n모델 저장 완료: {config.MODEL_PATH}")

    # 리포트 자동 생성을 위해 평가 지표를 JSON으로 저장한다.
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": "CatBoostClassifier (sklearn Pipeline)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(float(accuracy), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "top_features": feature_importance.head(5).to_dict(orient="records"),
        "model_path": str(config.MODEL_PATH.relative_to(config.PROJECT_ROOT)),
    }
    config.MODEL_METRICS_JSON_PATH.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"평가 지표 저장 완료: {config.MODEL_METRICS_JSON_PATH.name}")


def visualize_results(y_test, predictions, probabilities, feature_importance, roc_auc):
    """Confusion Matrix, ROC Curve, Feature Importance를 한 화면에 그린다."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(21, 6), layout="constrained")

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, predictions)
    cm_percentage = cm / cm.sum(axis=1, keepdims=True) * 100  # 실제 클래스별 비율%

    annotations = [
        [
            f"{cm[row, col]:,}\n({cm_percentage[row, col]:.1f}%)"
            for col in range(cm.shape[1])
        ]
        for row in range(cm.shape[0])
    ]

    sns.heatmap(
        cm,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["<=50K", ">50K"],
        yticklabels=["<=50K", ">50K"],
        ax=axes[0],
    )

    axes[0].set_title("Confusion Matrix", fontsize=15)
    axes[0].set_xlabel("Predicted label")
    axes[0].set_ylabel("Actual label")

    # 2. ROC Curve
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)

    axes[1].plot(
        false_positive_rate,
        true_positive_rate,
        linewidth=2,
        label=f"CatBoost (AUC = {roc_auc:.4f})",
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random classifier")

    axes[1].set_title("ROC Curve", fontsize=15)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    # 3. Feature Importance
    top_features = feature_importance.head(10).sort_values("importance", ascending=True)

    axes[2].barh(top_features["feature"], top_features["importance"], color="steelblue")

    axes[2].set_title("Top 10 Feature Importance", fontsize=15)
    axes[2].set_xlabel("Importance")
    axes[2].set_ylabel("Feature")

    plt.suptitle("Adult Income Classification Results", fontsize=18, fontweight="bold")

    plt.savefig(config.MODEL_EVAL_CHART_PATH, dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
