"""
Задача 3
Линейная регрессия логарифма курса USD/RUB (RUB=X) на логарифм цены нефти Brent (BZ=F)
Период: последние 10 лет

Модель: log(USD/RUB) = a + b * log(Brent) + e

Сохраняет:
  - dz3/task3_summary.txt — отчёт OLS со значимостью параметров
  - dz3/task3_scatter_loglog.png — лог-лог scatter с линией регрессии
  - dz3/task3_residuals.png — диагностика остатков (время, гист., ACF, QQ)
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf


def download_close(ticker: str, start_date: str, end_date: str) -> pd.Series:
    df = yf.download(ticker, start=start_date, end=end_date, interval="1d", progress=False)
    if df.empty:
        raise RuntimeError(f"Не удалось загрузить данные: {ticker}")
    s = df["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s.name = ticker
    s = s.astype(float)
    return s


def fit_loglog_ols(y: pd.Series, x: pd.Series):
    data = pd.concat([y, x], axis=1, join="inner").dropna()
    data.columns = ["USD_RUB", "BRENT"]
    data = data[(data["USD_RUB"] > 0) & (data["BRENT"] > 0)].copy()
    data["log_y"] = np.log(data["USD_RUB"])
    data["log_x"] = np.log(data["BRENT"])
    X = sm.add_constant(data["log_x"], has_constant="add")
    model = sm.OLS(data["log_y"], X).fit()
    return model, data


def save_summary(model, path: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(model.summary().as_text())


def plot_scatter_loglog(data: pd.DataFrame, out_path: str):
    plt.figure(figsize=(8, 6))
    plt.scatter(data["log_x"], data["log_y"], s=10, alpha=0.6, label="Наблюдения")
    coef = np.polyfit(data["log_x"], data["log_y"], 1)
    xs = np.linspace(data["log_x"].min(), data["log_x"].max(), 200)
    ys = coef[0] * xs + coef[1]
    plt.plot(xs, ys, color="crimson", linewidth=2, label="Регрессия")
    plt.title("Лог-лог: log(USD/RUB) ~ log(Brent)")
    plt.xlabel("log(Brent)")
    plt.ylabel("log(USD/RUB)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_residuals(model, out_path: str):
    resid = model.resid
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(resid.index, resid.values, linewidth=1)
    axes[0, 0].set_title("Остатки во времени")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].hist(resid.dropna(), bins=40, edgecolor='black', alpha=0.7)
    axes[0, 1].set_title("Гистограмма остатков")
    axes[0, 1].grid(alpha=0.3)

    plot_acf(resid.dropna(), lags=40, ax=axes[1, 0], alpha=0.05)
    axes[1, 0].set_title("ACF остатков")

    qqplot(resid.dropna(), line='s', ax=axes[1, 1])
    axes[1, 1].set_title("QQ-plot остатков")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    dz_dir = os.path.dirname(__file__)
    out_summary = os.path.join(dz_dir, "task3_summary.txt")
    out_scatter = os.path.join(dz_dir, "task3_scatter_loglog.png")
    out_resid = os.path.join(dz_dir, "task3_residuals.png")
    dz2_dir = os.path.abspath(os.path.join(dz_dir, "..", "dz2"))

    end_date = pd.Timestamp.today().strftime('%Y-%m-%d')
    start_date = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')

    print("Скачиваю данные за 10 лет...")
    usd_rub = download_close("RUB=X", start_date, end_date)
    brent = download_close("BZ=F", start_date, end_date)

    print("Оцениваю log(USD/RUB) ~ log(Brent)...")
    model, data = fit_loglog_ols(usd_rub, brent)
    print(model.summary())

    print("Сохраняю результаты...")
    save_summary(model, out_summary)
    plot_scatter_loglog(data, out_scatter)
    model.resid.index = data.index
    plot_residuals(model, out_resid)

    print("Готово.")
    print(f"Summary: {out_summary}")
    print(f"Scatter: {out_scatter}")
    print(f"Residuals: {out_resid}")

    # Опционально: скопировать имеющиеся артефакты task3 из dz2 в dz3
    try:
        import shutil
        for name in [
            "task3_summary.txt",
            "task3_scatter_loglog.png",
            "task3_residuals.png",
        ]:
            src = os.path.join(dz2_dir, name)
            dst = os.path.join(dz_dir, name)
            if os.path.exists(src):
                shutil.copy2(src, dst)
    except Exception:
        pass


if __name__ == "__main__":
    main()


