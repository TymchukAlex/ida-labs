"""Реалізація підсумкового проєкту: прогноз відтоку клієнтів Telco (варіант 18)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
RESOURCE_DIR = ROOT / "resources"
OUTPUT_DIR = ROOT / "outputs" / "lab4"
FIGURE_DIR = ROOT / "figures" / "lab4"
RANDOM_STATE = 18
DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)}")


def load_data() -> pd.DataFrame:
    frame = pd.read_csv(RESOURCE_DIR / DATA_FILE)
    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    frame = frame.drop_duplicates().reset_index(drop=True)
    return frame


def exploratory_analysis(frame: pd.DataFrame) -> dict[str, object]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    numeric = frame.select_dtypes(include="number")
    target_counts = frame["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)
    target_counts.rename_axis("Churn").to_csv(OUTPUT_DIR / "churn_class_balance.csv")
    numeric.describe(percentiles=[0.25, 0.5, 0.75]).transpose().to_csv(OUTPUT_DIR / "numeric_descriptive_statistics.csv")

    fig, ax = plt.subplots(figsize=(6, 4))
    target_counts.plot(kind="bar", color=["#345995", "#e84855"], ax=ax)
    ax.set(title="Розподіл цільової змінної Churn", xlabel="Відтік", ylabel="Кількість клієнтів")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "churn_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(data=frame, x="tenure", hue="Churn", bins=30, stat="density", common_norm=False,
                 element="step", fill=False, ax=ax)
    ax.set(title="Стаж клієнта за класом відтоку", xlabel="Стаж, місяці", ylabel="Щільність")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "tenure_by_churn.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=frame, x="Churn", y="MonthlyCharges", hue="Churn", order=["No", "Yes"],
                hue_order=["No", "Yes"], palette={"No": "#345995", "Yes": "#e84855"}, dodge=False, legend=False, ax=ax)
    ax.set(title="Щомісячна плата за класом відтоку", xlabel="Відтік", ylabel="Щомісячна плата")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "monthly_charges_by_churn.png", dpi=160)
    plt.close(fig)

    if len(numeric.columns) > 1:
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Кореляції числових ознак")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "numeric_correlations.png", dpi=160)
        plt.close(fig)

    service = pd.crosstab(frame["InternetService"], frame["Churn"], normalize="index").reindex(columns=["No", "Yes"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    service.plot(kind="bar", stacked=True, color=["#345995", "#e84855"], ax=ax)
    ax.set(title="Частка відтоку за типом інтернет-послуги", xlabel="InternetService", ylabel="Частка")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Churn")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "internet_service_churn.png", dpi=160)
    plt.close(fig)

    outlier_summary = {}
    for column in numeric.columns:
        if numeric[column].nunique(dropna=True) <= 2:
            continue  # Бінарні прапорці не трактуються як неперервні викиди.
        q1, q3 = numeric[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_summary[column] = int(((numeric[column] < q1 - 1.5 * iqr) | (numeric[column] > q3 + 1.5 * iqr)).sum())
    missing = frame.isna().sum()
    summary = {
        "data_origin": "Локальний ресурс курсу WA_Fn-UseC_-Telco-Customer-Churn.csv; тема 1.1 Telco Customer Churn із переліку завдання Moodle.",
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "features": list(frame.columns),
        "duplicates_after_cleaning": int(frame.duplicated().sum()),
        "missing_values": missing[missing > 0].astype(int).to_dict(),
        "class_balance": target_counts.astype(int).to_dict(),
        "churn_rate": float((frame["Churn"] == "Yes").mean()),
        "numeric_descriptive_statistics": numeric.describe().to_dict(),
        "iqr_outlier_counts": outlier_summary,
        "research_questions": [
            "Чи відрізняється розподіл tenure між клієнтами, що залишились, і тими, хто пішов?",
            "Чи покращують договірні та сервісні ознаки прогноз Churn порівняно з одним tenure?",
        ],
        "group_comparison": {
            "median_tenure_months": frame.groupby("Churn")["tenure"].median().to_dict(),
            "mean_monthly_charges": frame.groupby("Churn")["MonthlyCharges"].mean().to_dict(),
            "churn_rate_by_internet_service": frame.groupby("InternetService")["Churn"].apply(lambda values: float((values == "Yes").mean())).to_dict(),
        },
        "preprocessing": [
            "customerID вилучено як ідентифікатор без прогнозної семантики.",
            "TotalCharges перетворено на числову ознаку; порожні значення заповнюються медіаною в train Pipeline.",
            "Категоріальні ознаки one-hot encoded; числові стандартизуються всередині Pipeline.",
            "Поділ stratified 80/20 із seed=18; усі перетворення навчаються лише на train.",
        ],
    }
    (OUTPUT_DIR / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    return summary


def _build_pipeline(frame: pd.DataFrame, classifier) -> Pipeline:
    features = frame.drop(columns=["Churn", "customerID"])
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("numeric", numeric, numeric_columns), ("categorical", categorical, categorical_columns)],
                             remainder="drop", sparse_threshold=0)
    return Pipeline([("prep", prep), ("model", classifier)])


def run_models(frame: pd.DataFrame) -> dict[str, object]:
    x = frame.drop(columns=["Churn", "customerID"])
    y = (frame["Churn"] == "Yes").astype(int)
    x_train, x_valid, y_train, y_valid = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    classifiers = {
        "logistic_regression": LogisticRegression(max_iter=2500, class_weight="balanced", random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=1),
        "extra_trees": ExtraTreesClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1),
    }
    pipelines = {name: _build_pipeline(frame, model) for name, model in classifiers.items()}
    cv_scores: dict[str, dict[str, float]] = {}
    for name, model in pipelines.items():
        scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1)
        cv_scores[name] = {"mean_macro_f1": float(scores.mean()), "std": float(scores.std())}
    tenure_only = Pipeline([("scale", StandardScaler()),
                            ("model", LogisticRegression(max_iter=2500, class_weight="balanced", random_state=RANDOM_STATE))])
    tenure_only_scores = cross_val_score(tenure_only, x_train[["tenure"]], y_train, cv=cv, scoring="f1_macro", n_jobs=1)
    selected_name = max(cv_scores, key=lambda name: cv_scores[name]["mean_macro_f1"])
    selected_pipeline = pipelines[selected_name]

    # Підбір параметрів для алгоритму з найкращим початковим CV-результатом.
    if selected_name == "logistic_regression":
        param_grid = {"model__C": [0.1, 1.0, 10.0]}
    else:
        param_grid = {
            "model__n_estimators": [150, 300],
            "model__max_depth": [None, 14],
            "model__min_samples_leaf": [1, 3],
        }
    search = GridSearchCV(selected_pipeline, param_grid, cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
                          scoring="f1_macro", n_jobs=1, refit=True)
    search.fit(x_train, y_train)
    best_model = search.best_estimator_
    best_prediction = best_model.predict(x_valid)
    best_probability = best_model.predict_proba(x_valid)[:, 1]

    # Порівняти з наступною моделлю за початковим CV та перевірити discordant pairs на holdout.
    ranked = sorted(cv_scores, key=lambda name: cv_scores[name]["mean_macro_f1"], reverse=True)
    comparator_name = ranked[1] if len(ranked) > 1 else ranked[0]
    comparator = pipelines[comparator_name].fit(x_train, y_train)
    comparator_prediction = comparator.predict(x_valid)
    n_best_only = int(((best_prediction == y_valid) & (comparator_prediction != y_valid)).sum())
    n_comparator_only = int(((best_prediction != y_valid) & (comparator_prediction == y_valid)).sum())
    discordant = n_best_only + n_comparator_only
    p_value = float(binomtest(min(n_best_only, n_comparator_only), n=discordant, p=0.5, alternative="two-sided").pvalue) if discordant else 1.0

    matrix = confusion_matrix(y_valid, best_prediction, labels=[0, 1])
    report = classification_report(y_valid, best_prediction, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(OUTPUT_DIR / "classification_report.csv")
    pd.DataFrame(matrix, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(cv_scores)
    ax.bar(names, [cv_scores[name]["mean_macro_f1"] for name in names],
           yerr=[cv_scores[name]["std"] for name in names], capsize=4, color=["#345995", "#03CEA4", "#e84855"])
    ax.set(title="5-fold CV: порівняння моделей", xlabel="Модель", ylabel="Macro F1")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "model_cv_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], ax=ax)
    ax.set(title="Матриця помилок на validation", xlabel="Прогноз", ylabel="Факт")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_valid, best_probability)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC-AUC={roc_auc_score(y_valid, best_probability):.3f}", color="#345995")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(title="ROC-крива на validation", xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "roc_curve.png", dpi=160)
    plt.close(fig)

    result = {
        "n_train": int(len(x_train)),
        "n_validation": int(len(x_valid)),
        "seed": RANDOM_STATE,
        "cv_macro_f1": cv_scores,
        "tenure_only_baseline_cv_macro_f1": {"mean": float(tenure_only_scores.mean()), "std": float(tenure_only_scores.std())},
        "selected_algorithm": selected_name,
        "hyperparameter_search_best_params": search.best_params_,
        "hyperparameter_search_best_cv_macro_f1": float(search.best_score_),
        "validation_accuracy": float(accuracy_score(y_valid, best_prediction)),
        "validation_precision_yes": float(precision_score(y_valid, best_prediction, zero_division=0)),
        "validation_recall_yes": float(recall_score(y_valid, best_prediction, zero_division=0)),
        "validation_macro_f1": float(f1_score(y_valid, best_prediction, average="macro")),
        "validation_roc_auc": float(roc_auc_score(y_valid, best_probability)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "algorithm_notes": {
            "logistic_regression": "Лінійний і найпростіший для пояснення; обмежений лінійною межею рішення.",
            "random_forest": "Ураховує нелінійності та взаємодії; складніше пояснювати окремий прогноз.",
            "extra_trees": "Додаткова рандомізація розбиттів знижує дисперсію, але може інакше зміщувати recall рідкісного класу.",
        },
        "hypothesis_test": {
            "method": "Точний двосторонній біноміальний тест McNemar на різних прогнозах validation-вибірки",
            "H0": "Моделі мають однакову ймовірність правильної відповіді серед пар із різними прогнозами.",
            "H1": "Ймовірності правильної відповіді моделей серед пар із різними прогнозами відрізняються.",
            "model_1": selected_name + " (tuned)",
            "model_2": comparator_name,
            "model_1_only_correct": n_best_only,
            "model_2_only_correct": n_comparator_only,
            "discordant_pairs": discordant,
            "p_value": p_value,
            "alpha": 0.05,
            "decision": "відхилити H0" if p_value < 0.05 else "не відхиляти H0",
            "interpretation": "Тест порівнює частоту правильних відповідей лише серед пар із різними прогнозами; відсутність значущості не доводить еквівалентність моделей.",
        },
    }
    pd.DataFrame({"actual": y_valid, "selected_prediction": best_prediction, "comparison_prediction": comparator_prediction,
                  "selected_probability": best_probability}, index=y_valid.index).to_csv(OUTPUT_DIR / "validation_predictions.csv", index_label="row")
    return result


def run() -> dict[str, object]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_data()
    eda = exploratory_analysis(frame)
    models = run_models(frame)
    summary = {"project": "Telco Customer Churn", "variant": 18, "eda": eda, "models": models}
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default))
    return summary


if __name__ == "__main__":
    run()
