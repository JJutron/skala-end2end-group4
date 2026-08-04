"""sklearn Pipeline 구조와 실제 학습·예측 동작을 검증한다.

채점 기준의 "Pipeline 객체로 전처리 + 모델 구성"이 실제로 지켜지는지,
저장된 모델 파일을 다시 불러와 예측까지 문제없이 이어지는지 확인한다.
"""

import joblib
import pytest
from sklearn.pipeline import Pipeline
from train_catboost import build_pipeline, load_cleaned_data

from end2end_group4 import config


def test_build_pipeline_is_sklearn_pipeline():
    """Pipeline이 전처리(ColumnTransformer) + CatBoost 두 단계로 구성돼야 한다."""
    pipeline, cat_feature_indices = build_pipeline()

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps.keys()) == ["preprocessor", "model"]
    assert cat_feature_indices == list(
        range(
            len(config.NUMERIC_COLUMNS),
            len(config.NUMERIC_COLUMNS) + len(config.CATEGORICAL_COLUMNS),
        )
    )


@pytest.mark.skipif(
    not config.CLEANED_DATA_PATH.exists(),
    reason="정제 데이터가 아직 생성되지 않았습니다. 먼저 python main.py를 실행하세요.",
)
def test_pipeline_fits_and_predicts_on_sample():
    """작은 샘플로 Pipeline이 학습·예측까지 문제없이 동작하는지 확인한다."""
    df = load_cleaned_data().sample(n=500, random_state=config.RANDOM_STATE)
    X = df[config.NUMERIC_COLUMNS + config.CATEGORICAL_COLUMNS]
    y = df[config.TARGET_COLUMN].eq(">50K").astype(int)

    pipeline, _ = build_pipeline()
    pipeline.fit(X, y)
    predictions = pipeline.predict(X)

    assert len(predictions) == len(y)
    assert set(predictions.tolist()).issubset({0, 1})


@pytest.mark.skipif(
    not config.MODEL_PATH.exists(),
    reason="저장된 모델이 없습니다. 먼저 python main.py를 실행하세요.",
)
def test_saved_model_is_pipeline_and_predicts():
    """저장된 모델 파일이 Pipeline이고, 정제 데이터로 정상 예측이 가능해야 한다."""
    pipeline = joblib.load(config.MODEL_PATH)
    assert isinstance(pipeline, Pipeline)

    df = load_cleaned_data().head(50)
    X = df[config.NUMERIC_COLUMNS + config.CATEGORICAL_COLUMNS]
    predictions = pipeline.predict(X)
    probabilities = pipeline.predict_proba(X)[:, 1]

    assert len(predictions) == len(X)
    assert set(predictions.tolist()).issubset({0, 1})
    assert ((0 <= probabilities) & (probabilities <= 1)).all()
