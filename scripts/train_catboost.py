from pathlib import Path
import joblib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from catboost import CatBoostClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

'''
CatBoost = Gradient Boosting 알고리즘으로,
특히 범주형 변수(categorical feature) 처리에 강점
'''

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "adult.csv"
COLUMN_NAMES = [ ## data처리 과정에서 selection
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]


#데이터 로딩
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path.resolve()}")

    # 먼저 헤더가 있는 CSV로 읽기
    df = pd.read_csv(path, skipinitialspace=True)

    target_candidates = {"income", "class", "target"}

    # target 컬럼이 없다면 UCI 원본처럼 헤더가 없는 파일로 다시 읽기
    if not target_candidates.intersection(df.columns):
        df = pd.read_csv(
            path,
            names=COLUMN_NAMES,
            skipinitialspace=True,
            na_values=["?", " ?"],
        )

    # 컬럼 이름 및 문자열 공백 정리
    df.columns = df.columns.str.strip()

    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.strip()

    return df


def main():
    df = load_data(DATA_PATH)
    target_column = "income"

    print("데이터 크기:", df.shape)
    print("\n타깃 분포:")
    print(df[target_column].value_counts(dropna=False))

    # <=50K → 0 / >50K → 1
    target_text = (
        df[target_column]
        .astype(str)
        .str.strip()
        .str.replace(".", "", regex=False)
    )
    y = target_text.eq(">50K").astype(int)
    X = df.drop(columns=[target_column]).copy()

    categorical_columns = X.select_dtypes(
    include=["object", "string", "category"]).columns.tolist()
    
## 결측치 처리한 데이터는 아래 코드 필요 없음
    # CatBoost 범주형 -> 문자열로 변환
    for column in categorical_columns:
        X[column] = X[column].fillna("Unknown").astype(str)

    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2,
                                                        random_state=42,
                                                        stratify=y)

    model = CatBoostClassifier(
        iterations=300,
        depth=10,
        learning_rate=0.03,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        verbose=50,
        allow_writing_files=False,
        early_stopping_rounds=30,
    )

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_columns,
        eval_set=(X_test, y_test),
    )

    predictions = model.predict(X_test).astype(int).ravel()
    probabilities = model.predict_proba(X_test)[:, 1]

    feature_importance = (
            pd.DataFrame(
                {
                    "feature": X.columns,
                    "importance": model.feature_importances_,
                }
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    #결과 출력
    visualize_results(y_test=y_test,
                      predictions=predictions,
                      probabilities=probabilities,
                      feature_importance=feature_importance)                 

    
    # 학습된 모델 저장
    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "model_catboost.joblib"
    joblib.dump(model, model_path)
    print(f"\n모델 저장 완료: {model_path}")


##결과 시각화 함수
def visualize_results(
    y_test,
    predictions,
    probabilities,
    feature_importance,
):
    output_dir = PROJECT_ROOT / "reports" / "figures"
    output_dir.mkdir(exist_ok=True)

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(21, 6),
        layout="constrained",
    )

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, predictions)
    cm_percentage = cm / cm.sum(axis=1, keepdims=True) * 100 # 실제 클래스별 비율%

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
    false_positive_rate, true_positive_rate, _ = roc_curve(
        y_test,
        probabilities,
    )
    roc_auc = roc_auc_score(y_test, probabilities)

    axes[1].plot(
        false_positive_rate,
        true_positive_rate,
        linewidth=2,
        label=f"CatBoost (AUC = {roc_auc:.4f})",
    )
    axes[1].plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier",
    )

    axes[1].set_title("ROC Curve", fontsize=15)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    # 3. Feature Importance
    top_features = feature_importance.head(10).sort_values(
        "importance",
        ascending=True,
    )

    axes[2].barh(
        top_features["feature"],
        top_features["importance"],
        color="steelblue",
    )

    axes[2].set_title("Top 10 Feature Importance", fontsize=15)
    axes[2].set_xlabel("Importance")
    axes[2].set_ylabel("Feature")

    plt.suptitle(
        "Adult Income Classification Results",
        fontsize=18,
        fontweight="bold",
    )
    output_path = output_dir / "model_evaluation.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()
    plt.close()


if __name__ == "__main__":
    main()
