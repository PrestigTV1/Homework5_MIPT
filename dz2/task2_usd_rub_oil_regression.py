"""
Задание 2
Линейная регрессия курса USD/RUB (RUB=X) по цене на нефть Brent (BZ=F)
Период: последние 10 лет

Модель уровней (для сравнения с задачей 3):
  USD_RUB = beta0 + beta1 * Brent + e

Будут сохранены:
  - dz2/regression_summary_levels.txt — отчёт OLS (уровни)
  - dz2/scatter_levels_usd_rub_vs_oil.png — scatter в уровнях
  - dz2/residuals_levels.png — диагностика остатков
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf


def download_series(ticker: str, start_date: str, end_date: str) -> pd.Series:
    df = yf.download(ticker, start=start_date, end=end_date, interval="1d", progress=False)
    if df.empty:
        raise RuntimeError(f"Не удалось загрузить данные для {ticker}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        # На случай многомерных колонок вернём первый столбец как Series
        close = close.iloc[:, 0]
    close = close.astype(float)
    close.name = ticker
    return close


def build_levels_ols(y: pd.Series, x: pd.Series):
    data = pd.concat([y, x], axis=1, join="inner").dropna()
    data.columns = ["USD_RUB", "BRENT"]
    X = sm.add_constant(data["BRENT"], has_constant="add")
    model = sm.OLS(data["USD_RUB"], X).fit()
    return model, data


def save_summary(model: sm.regression.linear_model.RegressionResultsWrapper, path: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(model.summary().as_text())


def plot_scatter_levels(data: pd.DataFrame, out_path: str):
    plt.figure(figsize=(8, 6))
    plt.scatter(data["BRENT"], data["USD_RUB"], s=10, alpha=0.6, label="Наблюдения")
    coeffs = np.polyfit(data["BRENT"], data["USD_RUB"], 1)
    xs = np.linspace(data["BRENT"].min(), data["BRENT"].max(), 200)
    ys = coeffs[0] * xs + coeffs[1]
    plt.plot(xs, ys, color="crimson", linewidth=2, label="Регрессия")
    plt.title("Уровни: USD/RUB ~ Brent")
    plt.xlabel("Brent")
    plt.ylabel("USD/RUB")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_residuals_diagnostics(model, out_path: str):
    resid = model.resid

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Остатки во времени
    axes[0, 0].plot(resid.index, resid.values, linewidth=1)
    axes[0, 0].set_title("Остатки во времени")
    axes[0, 0].grid(alpha=0.3)

    # Гистограмма остатков
    axes[0, 1].hist(resid.dropna(), bins=40, edgecolor='black', alpha=0.7)
    axes[0, 1].set_title("Гистограмма остатков")
    axes[0, 1].grid(alpha=0.3)

    # ACF остатков
    plot_acf(resid.dropna(), lags=40, ax=axes[1, 0], alpha=0.05)
    axes[1, 0].set_title("ACF остатков")

    # QQ-plot
    qqplot(resid.dropna(), line='s', ax=axes[1, 1])
    axes[1, 1].set_title("QQ-plot остатков")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    dz_dir = os.path.dirname(__file__)
    out_summary = os.path.join(dz_dir, "regression_summary_levels.txt")
    out_scatter = os.path.join(dz_dir, "scatter_levels_usd_rub_vs_oil.png")
    out_resid = os.path.join(dz_dir, "residuals_levels.png")
    out_conclusions = os.path.join(dz_dir, "conclusions_ru_levels.txt")

    end_date = pd.Timestamp.today().strftime('%Y-%m-%d')
    start_date = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')

    print("Скачиваю данные...")
    usd_rub = download_series("RUB=X", start_date, end_date)  # USD/RUB
    brent = download_series("BZ=F", start_date, end_date)     # Brent
    print("Данные загружены. Объединяю по датам...")

    # Объединение и сортировка
    merged = pd.concat([usd_rub, brent], axis=1, join="inner").dropna()
    merged.columns = ["USD_RUB", "BRENT"]
    merged = merged.sort_index()

    print("Строю OLS в уровнях: USD/RUB ~ BRENT")
    model, data_lv = build_levels_ols(merged["USD_RUB"], merged["BRENT"])
    print(model.summary())

    print("Сохраняю результаты...")
    save_summary(model, out_summary)
    plot_scatter_levels(data_lv, out_scatter)
    model.resid.index = data_lv.index
    plot_residuals_diagnostics(model, out_resid)

    # Итоговые выводы на русском
    dw = sm.stats.stattools.durbin_watson(model.resid)
    n_obs = int(model.nobs)
    beta0 = float(model.params.get("const", float('nan')))
    beta1 = float(model.params.get("BRENT", float('nan')))
    p_beta0 = float(model.pvalues.get("const", float('nan')))
    p_beta1 = float(model.pvalues.get("BRENT", float('nan')))
    r2 = float(model.rsquared)

    conclusions = []
    conclusions.append("Задание 2 — линейная регрессия в уровнях: USD/RUB ~ Brent")
    conclusions.append("")
    conclusions.append(f"Период данных: {start_date} — {end_date}; наблюдений: {n_obs}")
    conclusions.append("Модель: USD/RUB = beta0 + beta1 * Brent + e")
    conclusions.append("")
    conclusions.append("Оценки и значимость параметров:")
    conclusions.append(f"  beta0 (константа) = {beta0:.4f}, p-value = {p_beta0:.4g}")
    conclusions.append(f"  beta1 (Brent) = {beta1:.4f}, p-value = {p_beta1:.4g}")
    conclusions.append(f"  R^2 = {r2:.3f}")
    conclusions.append(f"  Durbin–Watson = {dw:.3f}")
    conclusions.append("")
    conclusions.append("Выводы:")
    # Значимость
    if p_beta1 < 0.05:
        conclusions.append("- Коэффициент при цене на нефть статистически значим (p<0.05).")
    else:
        conclusions.append("- Коэффициент при цене на нефть НЕ является статистически значимым (p>=0.05).")
    # Знак и интерпретация
    if not np.isnan(beta1):
        if beta1 > 0:
            conclusions.append("- Знак beta1 положительный: рост нефти ассоциирован с ростом USD/RUB (ослаблением рубля) в уровнях.")
        elif beta1 < 0:
            conclusions.append("- Знак beta1 отрицательный: рост нефти ассоциирован с падением USD/RUB (укреплением рубля) в уровнях.")
    # Качество
    conclusions.append("- Объясняющая сила модели невысока (малый R^2), нефть объясняет лишь небольшую часть вариации курса.")
    # Автокорреляция
    if dw < 1.5:
        conclusions.append("- Низкий Durbin–Watson указывает на положительную автокорреляцию остатков; стандартные ошибки могут быть смещены.")
        conclusions.append("  Рекомендуется использовать робастные ковариации (Ньюи–Уэста) и/или динамические модели (ARIMA/VAR).")
    conclusions.append("")
    conclusions.append("См. файлы: regression_summary_levels.txt (отчёт), scatter_levels_usd_rub_vs_oil.png (график), residuals_levels.png (диагностика).")

    with open(out_conclusions, "w", encoding="utf-8") as f:
        f.write("\n".join(conclusions))

    print("Готово.")
    print(f"Summary: {out_summary}")
    print(f"Scatter: {out_scatter}")
    print(f"Residuals: {out_resid}")
    print(f"Conclusions: {out_conclusions}")


if __name__ == "__main__":
    main()


