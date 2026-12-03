"""Навчальний розв'язок лабораторної роботи 1 (варіант 18).

Запуск із каталогу Lab/ida-labs:
    python lab1_solution.py
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parent
RESOURCE_DIR = ROOT / "resources"
OUTPUT_DIR = ROOT / "outputs" / "lab1"
FIGURE_DIR = ROOT / "figures" / "lab1"
RANDOM_STATE = 18


class _TextExtractor(HTMLParser):
    """Збирає видимий текст HTML, пропускаючи службові блоки."""

    _ignored = {"script", "style", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._ignored:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._ignored and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())


def parse_web_page(url: str, timeout: int = 20) -> str:
    """Завантажити HTML-сторінку та повернути її текст без тегів."""
    response = requests.get(url, timeout=timeout, headers={"User-Agent": "IDA-lab-example/1.0"})
    response.raise_for_status()
    parser = _TextExtractor()
    parser.feed(response.text)
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def parse_api(api_url: str, output_path: Path | None = None) -> dict[str, Any] | list[Any]:
    """Отримати JSON з API та зберегти його у result.json."""
    response = requests.get(api_url, timeout=20, headers={"Accept": "application/vnd.github+json"})
    response.raise_for_status()
    payload = response.json()
    target = output_path or OUTPUT_DIR / "result.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _normalize_date(value: str | date | datetime | pd.Timestamp) -> str:
    parsed = pd.to_datetime(value, errors="raise")
    return parsed.strftime("%Y-%m-%d")


def parse_json(target_date: str, path: Path | None = None) -> list[dict[str, Any]]:
    """Повернути записи daily з weather.json для заданої дати."""
    source = path or RESOURCE_DIR / "weather.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    wanted = _normalize_date(target_date)
    daily = payload.get("daily", [])
    return [row for row in daily if _normalize_date(row["date"]) == wanted]


def parse_csv(target_date: str, path: Path | None = None) -> list[dict[str, Any]]:
    """Повернути рядки weather.csv за датою, приймаючи YYYY-M-D та ISO."""
    source = path or RESOURCE_DIR / "weather.csv"
    frame = pd.read_csv(source)
    date_column = "CET" if "CET" in frame.columns else frame.columns[0]
    wanted = pd.Timestamp(_normalize_date(target_date))
    parsed = pd.to_datetime(frame[date_column], errors="coerce")
    return frame.loc[parsed.dt.normalize() == wanted].to_dict(orient="records")


def visualize_weather(path: Path | None = None) -> list[Path]:
    """Створити часову діаграму, гістограму та матрицю кореляцій погоди."""
    source = path or RESOURCE_DIR / "weather.csv"
    frame = pd.read_csv(source)
    date_column = "CET" if "CET" in frame.columns else frame.columns[0]
    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    numeric = frame.select_dtypes(include="number")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    temperature_columns = [c for c in ["Mean TemperatureC", "Max TemperatureC", "Min TemperatureC"] if c in frame]
    if temperature_columns:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        sample = frame.dropna(subset=[date_column]).iloc[:: max(1, len(frame) // 800)]
        for column in temperature_columns:
            ax.plot(sample[date_column], sample[column], linewidth=0.8, label=column)
        ax.set(title="Температура в часі", xlabel="Дата", ylabel="Температура, °C")
        ax.legend(ncol=3, fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        out = FIGURE_DIR / "weather_temperatures.png"
        fig.savefig(out, dpi=160)
        plt.close(fig)
        saved.append(out)

    humidity_column = next((c for c in frame.columns if "Mean Humidity" in c), None)
    temp_column = next((c for c in frame.columns if c == "Mean TemperatureC"), None)
    if humidity_column and temp_column:
        fig, ax = plt.subplots(figsize=(7, 5))
        points = ax.scatter(frame[temp_column], frame[humidity_column], c=frame.index, s=10, alpha=0.55, cmap="viridis")
        ax.set(title="Зв'язок середньої температури й вологості", xlabel="Температура, °C", ylabel="Вологість, %")
        fig.colorbar(points, ax=ax, label="Номер спостереження")
        fig.tight_layout()
        out = FIGURE_DIR / "weather_temp_humidity.png"
        fig.savefig(out, dpi=160)
        plt.close(fig)
        saved.append(out)

    if not numeric.empty:
        corr = numeric.corr()
        fig, ax = plt.subplots(figsize=(9, 7))
        image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(corr.index)), corr.index, fontsize=7)
        ax.set_title("Кореляції метеорологічних ознак")
        fig.colorbar(image, ax=ax, shrink=0.8)
        fig.tight_layout()
        out = FIGURE_DIR / "weather_correlations.png"
        fig.savefig(out, dpi=160)
        plt.close(fig)
        saved.append(out)
    return saved


def _imputer(name: str):
    if name == "mean":
        return SimpleImputer(strategy="mean")
    if name == "median":
        return SimpleImputer(strategy="median")
    if name == "mode":
        return SimpleImputer(strategy="most_frequent")
    if name == "knn":
        return KNNImputer(n_neighbors=5, weights="distance")
    raise ValueError(f"Невідомий метод заповнення: {name}")


def evaluate_imputers(data: pd.DataFrame, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Оцінити заповнювачі на штучно прихованих значеннях у validation."""
    features = data.select_dtypes(include="number").drop(columns=["quality"], errors="ignore")
    x_train, x_valid = train_test_split(features, test_size=0.2, random_state=seed)
    x_valid_masked = x_valid.copy()
    rng = np.random.default_rng(seed)
    masks: dict[str, np.ndarray] = {}
    for column in x_valid.columns:
        observed = np.flatnonzero(x_valid[column].notna().to_numpy())
        count = max(1, int(round(0.1 * len(observed)))) if len(observed) else 0
        selected = rng.choice(observed, size=count, replace=False) if count else np.array([], dtype=int)
        mask = np.zeros(len(x_valid), dtype=bool)
        mask[selected] = True
        masks[column] = mask
        x_valid_masked.loc[mask, column] = np.nan

    rows: list[dict[str, float | str]] = []
    for name in ("mean", "median", "mode", "knn"):
        if name != "knn":
            fitted = _imputer(name).fit(x_train)
            completed = pd.DataFrame(fitted.transform(x_valid_masked), index=x_valid.index, columns=x_valid.columns)
        else:
            scaler = RobustScaler().fit(x_train)
            train_scaled = scaler.transform(x_train)
            valid_scaled = scaler.transform(x_valid_masked)
            fitted = _imputer(name).fit(train_scaled)
            completed_scaled = fitted.transform(valid_scaled)
            completed = pd.DataFrame(scaler.inverse_transform(completed_scaled), index=x_valid.index, columns=x_valid.columns)
        truth: list[float] = []
        predictions: list[float] = []
        for column, mask in masks.items():
            truth.extend(x_valid.loc[mask, column].astype(float).tolist())
            predictions.extend(completed.loc[mask, column].astype(float).tolist())
        rows.append({"method": name, "mae": float(np.mean(np.abs(np.asarray(truth) - np.asarray(predictions))))})
    return pd.DataFrame(rows).sort_values("mae", ignore_index=True)


def impute_and_normalize(path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Порівняти заповнювачі, застосувати найкращий і масштабувати ознаки."""
    source = path or RESOURCE_DIR / "Wine_Quality.csv"
    data = pd.read_csv(source)
    numeric_features = data.select_dtypes(include="number").drop(columns=["quality"], errors="ignore")
    scores = evaluate_imputers(data)
    selected = str(scores.iloc[0]["method"])
    full = numeric_features.copy()
    fitted = _imputer(selected).fit(full)
    imputed = pd.DataFrame(fitted.transform(full), columns=full.columns, index=full.index)
    scaler = RobustScaler()
    scaled = pd.DataFrame(scaler.fit_transform(imputed), columns=imputed.columns, index=imputed.index)
    result = data.copy()
    result.loc[:, imputed.columns] = imputed
    result.to_csv(OUTPUT_DIR / "wine_quality_imputed.csv", index=False)
    scaled.to_csv(OUTPUT_DIR / "wine_quality_robust_scaled.csv", index=False)
    scores.to_csv(OUTPUT_DIR / "imputation_validation.csv", index=False)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(scores["method"], scores["mae"], color=["#345995", "#03CEA4", "#FB4D3D", "#CA1551"])
    ax.set(title="MAE заповнення на validation (seed=18)", xlabel="Метод", ylabel="MAE")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "imputation_mae.png", dpi=160)
    plt.close(fig)

    missing_before = data.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    missing_before[missing_before > 0].plot(kind="bar", ax=ax, color="#345995")
    ax.set(title="Пропуски у вихідному наборі Wine Quality", xlabel="Ознака", ylabel="Кількість пропусків")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "wine_missing_values.png", dpi=160)
    plt.close(fig)

    plot_cols = list(imputed.columns[:4])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    pd.DataFrame({c: scaled[c] for c in plot_cols}).boxplot(ax=ax, rot=20)
    ax.set(title="Ознаки після RobustScaler", ylabel="Масштабоване значення")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "wine_robust_boxplot.png", dpi=160)
    plt.close(fig)
    return scores, result, selected


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    pages = {
        "chnu": "https://www.chnu.edu.ua/",
        "web_scraping": "https://en.wikipedia.org/wiki/Web_scraping",
    }
    scraped: dict[str, dict[str, Any]] = {}
    for name, url in pages.items():
        try:
            text = parse_web_page(url)
            scraped[name] = {"url": url, "characters": len(text), "preview": text[:255]}
        except requests.RequestException as error:
            scraped[name] = {"url": url, "error": str(error)}
    (OUTPUT_DIR / "scraped_pages.json").write_text(json.dumps(scraped, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        api_payload = parse_api("https://api.github.com/")
        api_summary = {"status": "ok", "keys": sorted(api_payload)[:20] if isinstance(api_payload, dict) else []}
    except requests.RequestException as error:
        api_summary = {"status": "unavailable", "error": str(error)}
    (OUTPUT_DIR / "api_summary.json").write_text(json.dumps(api_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # У JSON чотири дати, тому лишаю дату з умови та окремо перевіряю 18-й рядок CSV.
    json_date = "2024-08-19"
    csv_frame = pd.read_csv(RESOURCE_DIR / "weather.csv")
    csv_date = str(csv_frame.iloc[RANDOM_STATE - 1]["CET"])
    json_result = parse_json(json_date)
    csv_result = parse_csv(csv_date)
    (OUTPUT_DIR / "date_queries.json").write_text(
        json.dumps({"json_date": json_date, "json_rows": json_result, "csv_date_18th_row": csv_date, "csv_rows": csv_result}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    weather_figures = visualize_weather()

    scores, completed, selected = impute_and_normalize()
    summary = {
        "variant_seed": RANDOM_STATE,
        "scraped_pages": scraped,
        "api": api_summary,
        "json_rows_for_2024_08_19": len(json_result),
        "csv_18th_record_date": csv_date,
        "csv_rows_for_18th_record_date": len(csv_result),
        "weather_figures": [str(path.relative_to(ROOT)) for path in weather_figures],
        "wine_rows": int(len(completed)),
        "wine_missing_values_before": int(pd.read_csv(RESOURCE_DIR / "Wine_Quality.csv").isna().sum().sum()),
        "wine_missing_values_after": int(completed.isna().sum().sum()),
        "imputer_scores": scores.to_dict(orient="records"),
        "selected_imputer": selected,
        "scaler": "RobustScaler",
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
