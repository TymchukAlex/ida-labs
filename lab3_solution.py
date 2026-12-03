"""Навчальний розв'язок лабораторної роботи 3 (варіант 18)."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, SGDClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold, TimeSeriesSplit,
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import LinearSVC, SVC


ROOT = Path(__file__).resolve().parent
RESOURCE_DIR = ROOT / "resources"
OUTPUT_DIR = ROOT / "outputs" / "lab3"
FIGURE_DIR = ROOT / "figures" / "lab3"
RANDOM_STATE = 18
warnings.filterwarnings("ignore", category=UserWarning)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)}")


def _regression_experiment(name: str, frame: pd.DataFrame, features: list[str], target: str,
                           time_ordered: bool = False) -> dict[str, object]:
    data = frame[features + [target]].dropna().copy()
    x, y = data[features], data[target].astype(float)
    if time_ordered:
        split_at = int(len(data) * 0.8)
        x_train, x_valid = x.iloc[:split_at], x.iloc[split_at:]
        y_train, y_valid = y.iloc[:split_at], y.iloc[split_at:]
        cv = TimeSeriesSplit(n_splits=4)
    else:
        x_train, x_valid, y_train, y_valid = train_test_split(
            x, y, test_size=0.2, random_state=RANDOM_STATE
        )
        cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = []
    for degree in (1, 2, 3):
        model = Pipeline([
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scale", StandardScaler()),
            ("regressor", Ridge(alpha=1.0)),
        ])
        cv_rmse = -cross_val_score(model, x_train, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
        candidates.append({"degree": degree, "cv_rmse_mean": float(cv_rmse.mean()), "cv_rmse_std": float(cv_rmse.std()), "model": model})
    best = min(candidates, key=lambda row: row["cv_rmse_mean"])
    model = best["model"]
    model.fit(x_train, y_train)
    prediction = model.predict(x_valid)
    metrics = {
        "task": name,
        "n_rows": int(len(data)),
        "n_train": int(len(x_train)),
        "n_validation": int(len(x_valid)),
        "features": features,
        "target": target,
        "validation_scheme": "chronological 80/20" if time_ordered else "random 80/20, seed=18",
        "degree": int(best["degree"]),
        "cv_rmse_mean": float(best["cv_rmse_mean"]),
        "cv_rmse_std": float(best["cv_rmse_std"]),
        "mae": float(mean_absolute_error(y_valid, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y_valid, prediction))),
        "r2": float(r2_score(y_valid, prediction)),
        "candidates": [{k: v for k, v in row.items() if k != "model"} for row in candidates],
    }
    pred_frame = pd.DataFrame({"actual": y_valid.to_numpy(), "predicted": prediction}, index=y_valid.index)
    pred_frame.to_csv(OUTPUT_DIR / f"{name}_predictions.csv", index_label="row")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(y_valid, prediction, alpha=0.6, s=18, color="#345995")
    lo = float(min(y_valid.min(), prediction.min()))
    hi = float(max(y_valid.max(), prediction.max()))
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#e84855", linewidth=1.5)
    ax.set(title=f"{name}: прогноз проти факту", xlabel="Фактичне значення", ylabel="Прогноз")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{name}_actual_vs_predicted.png", dpi=160)
    plt.close(fig)
    return metrics


def run_regressions() -> list[dict[str, object]]:
    co2 = pd.read_csv(RESOURCE_DIR / "CO2_emission.csv")
    ice = pd.read_csv(RESOURCE_DIR / "ice_cream_selling_data.csv")
    power = pd.read_csv(RESOURCE_DIR / "powerconsumption.csv", parse_dates=["Datetime"])
    if "Temperature (°C)" not in ice.columns:
        ice.columns = ["Temperature (°C)", "Ice Cream Sales (units)"]
    power = power.sort_values("Datetime").reset_index(drop=True)
    power["Total_Consumption"] = power[["PowerConsumption_Zone1", "PowerConsumption_Zone2", "PowerConsumption_Zone3"]].sum(axis=1)
    return [
        _regression_experiment("co2", co2, ["Engine_Size"], "CO2_Emissions"),
        _regression_experiment("ice_cream", ice, ["Temperature (°C)"], "Ice Cream Sales (units)"),
        _regression_experiment("electricity", power, ["Temperature", "Humidity", "WindSpeed"], "Total_Consumption", time_ordered=True),
    ]


def run_heart_classification() -> dict[str, object]:
    frame = pd.read_csv(RESOURCE_DIR / "heart.csv").drop_duplicates().reset_index(drop=True)
    target = "output"
    y = frame[target].astype(int)
    x = frame.drop(columns=[target])
    x_train, x_valid, y_train, y_valid = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = {
        "logistic_regression": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
        "rbf_svc": Pipeline([("scale", StandardScaler()), ("model", SVC(C=1.0, kernel="rbf", class_weight="balanced"))]),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1),
    }
    cv_scores = {}
    for name, estimator in candidates.items():
        values = cross_val_score(estimator, x_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1)
        cv_scores[name] = {"mean_macro_f1": float(values.mean()), "std": float(values.std())}
    search = GridSearchCV(
        candidates["random_forest"],
        {"n_estimators": [200, 400], "max_features": ["sqrt", 0.7], "min_samples_leaf": [1, 2]},
        cv=cv, scoring="f1_macro", n_jobs=1,
    )
    search.fit(x_train, y_train)
    best = search.best_estimator_
    best.fit(x_train, y_train)
    prediction = best.predict(x_valid)
    probability = best.predict_proba(x_valid)[:, 1]
    cm = confusion_matrix(y_valid, prediction, labels=[0, 1])
    report = classification_report(y_valid, prediction, output_dict=True, zero_division=0)
    _write_confusion("heart", cm, ["0", "1"], "Heart dataset: матриця помилок")
    pd.DataFrame(report).transpose().to_csv(OUTPUT_DIR / "heart_classification_report.csv")
    return {
        "task": "heart condition label",
        "n_rows": int(len(frame)),
        "train": int(len(x_train)),
        "validation": int(len(x_valid)),
        "cv_macro_f1": cv_scores,
        "selected_model": "RandomForestClassifier",
        "best_params": search.best_params_,
        "best_cv_macro_f1": float(search.best_score_),
        "validation_accuracy": float(accuracy_score(y_valid, prediction)),
        "validation_macro_f1": float(f1_score(y_valid, prediction, average="macro")),
        "validation_roc_auc": float(roc_auc_score(y_valid, probability)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "interpretation": "Модель прогнозує мітку набору даних і не є клінічним інструментом діагностики.",
    }


def _write_confusion(name: str, matrix: np.ndarray, labels: list[str], title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set(title=title, xlabel="Прогноз", ylabel="Факт")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{name}_confusion_matrix.png", dpi=160)
    plt.close(fig)


def run_review_classification(sample_size: int = 6000) -> dict[str, object]:
    frame = pd.read_csv(RESOURCE_DIR / "reviews.csv", usecols=["Review", "Label"]).dropna()
    frame["Label"] = frame["Label"].astype(str)
    sampled_groups = [
        group.sample(n=min(len(group), max(1, round(sample_size * len(group) / len(frame)))), random_state=RANDOM_STATE)
        for _, group in frame.groupby("Label", sort=True)
    ]
    sample = pd.concat(sampled_groups, ignore_index=True)
    x_train, x_valid, y_train, y_valid = train_test_split(
        sample["Review"].astype(str), sample["Label"], test_size=0.2,
        random_state=RANDOM_STATE, stratify=sample["Label"]
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    classifiers = {
        "multinomial_nb": MultinomialNB(alpha=0.5),
        "sgd_log_loss": SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE),
        "linear_svc": LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE),
    }
    scores: dict[str, dict[str, float]] = {}
    pipelines = {}
    for name, classifier in classifiers.items():
        model = Pipeline([("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)), ("classifier", classifier)])
        values = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1)
        scores[name] = {"cv_macro_f1_mean": float(values.mean()), "cv_macro_f1_std": float(values.std())}
        pipelines[name] = model
    selected_name = max(scores, key=lambda key: scores[key]["cv_macro_f1_mean"])
    selected = pipelines[selected_name].fit(x_train, y_train)
    prediction = selected.predict(x_valid)
    labels = sorted(sample["Label"].unique())
    cm = confusion_matrix(y_valid, prediction, labels=labels)
    report = classification_report(y_valid, prediction, labels=labels, output_dict=True, zero_division=0)
    _write_confusion("reviews", cm, labels, "Coursera reviews: матриця помилок")
    pd.DataFrame(report).transpose().to_csv(OUTPUT_DIR / "reviews_classification_report.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ordered = sorted(scores.items(), key=lambda item: item[1]["cv_macro_f1_mean"], reverse=True)
    ax.bar([item[0] for item in ordered], [item[1]["cv_macro_f1_mean"] for item in ordered], color="#345995")
    ax.set(title="Порівняння моделей за 3-fold CV", xlabel="Класифікатор", ylabel="Macro F1")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "reviews_cv_macro_f1.png", dpi=160)
    plt.close(fig)
    pd.DataFrame({"text": x_valid, "actual": y_valid, "predicted": prediction}).to_csv(OUTPUT_DIR / "reviews_validation_predictions.csv", index=False)
    return {
        "task": "review rating from text",
        "source_rows": int(len(frame)),
        "sample_rows": int(len(sample)),
        "train": int(len(x_train)),
        "validation": int(len(x_valid)),
        "classes": labels,
        "cv_macro_f1": scores,
        "selected_model": selected_name,
        "validation_accuracy": float(accuracy_score(y_valid, prediction)),
        "validation_macro_f1": float(f1_score(y_valid, prediction, average="macro")),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "class_balance": sample["Label"].value_counts().sort_index().to_dict(),
    }


def run() -> dict[str, object]:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "variant_seed": RANDOM_STATE,
        "regression": run_regressions(),
        "heart_classification": run_heart_classification(),
        "review_classification": run_review_classification(),
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default))
    return summary


if __name__ == "__main__":
    run()
