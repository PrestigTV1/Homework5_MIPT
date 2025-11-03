"""
Задача 4
Исследование автокорреляции лог-приростов цены на нефть Brent (BZ=F)
Период: последние 10 лет

Шаги:
  1) Скачиваем дневные цены BZ=F
  2) Вычисляем лог-доходности: r_t = Δlog(Price_t)
  3) Визуализируем временной ряд r_t и его распределение
  4) Строим ACF/PACF для r_t
  5) Тест Ljung–Box на отсутствие автокорреляции (несколько лагов)

Сохраняет в dz4:
  - returns_timeseries.png — r_t и гистограмма
  - acf_pacf.png — ACF и PACF
  - ljungbox_results.csv — p-value по лагам
  - conclusions_ru.txt — краткие выводы
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox


def download_close(ticker: str, start_date: str, end_date: str) -> pd.Series:
    df = yf.download(ticker, start=start_date, end=end_date, interval="1d", progress=False)
    if df.empty:
        raise RuntimeError(f"Не удалось загрузить данные: {ticker}")
    s = df["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s = s.astype(float)
    s.name = ticker
    return s


def compute_log_returns(price: pd.Series) -> pd.Series:
    log_price = np.log(price)
    returns = log_price.diff().dropna()
    returns.name = "log_return"
    return returns


def plot_returns_ts_and_hist(returns: pd.Series, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Временной ряд
    axes[0].plot(returns.index, returns.values, linewidth=1)
    axes[0].set_title("Лог-доходности нефти (дневные)")
    axes[0].grid(alpha=0.3)
    # Гистограмма
    axes[1].hist(returns.dropna(), bins=60, edgecolor='black', alpha=0.7)
    axes[1].set_title("Распределение лог-доходностей")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_acf_pacf(returns: pd.Series, out_path: str, lags: int = 40):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plot_acf(returns.dropna(), lags=lags, alpha=0.05, ax=axes[0])
    axes[0].set_title("ACF лог-доходностей")
    plot_pacf(returns.dropna(), lags=lags, alpha=0.05, ax=axes[1])
    axes[1].set_title("PACF лог-доходностей")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def ljung_box_table(returns: pd.Series, lags_list, out_csv: str) -> pd.DataFrame:
    lb = acorr_ljungbox(returns.dropna(), lags=lags_list, return_df=True)
    lb.to_csv(out_csv, index=True)
    return lb


def main():
    dz_dir = os.path.dirname(__file__)
    out_ts = os.path.join(dz_dir, "returns_timeseries.png")
    out_correlogram = os.path.join(dz_dir, "acf_pacf.png")
    out_lb = os.path.join(dz_dir, "ljungbox_results.csv")
    out_concl = os.path.join(dz_dir, "conclusions_ru.txt")

    end_date = pd.Timestamp.today().strftime('%Y-%m-%d')
    start_date = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')

    print("Скачиваю цены BZ=F за 10 лет...")
    price = download_close("BZ=F", start_date, end_date)
    returns = compute_log_returns(price)

    print("Строю графики и коррелограммы...")
    plot_returns_ts_and_hist(returns, out_ts)
    plot_acf_pacf(returns, out_correlogram, lags=40)

    print("Ljung–Box...")
    lb = ljung_box_table(returns, lags_list=[5, 10, 20, 40], out_csv=out_lb)

    # Краткие выводы
    lines = []
    lines.append("Задача 4 — автокорреляция лог-доходностей нефти (BZ=F)")
    lines.append("")
    lines.append(f"Период: {start_date} — {end_date}; наблюдений: {len(returns)}")
    lines.append("Основные результаты:")
    # Часто для дневных доходностей ACF близка к нулю, проверим по Ljung–Box
    for lag in [5, 10, 20, 40]:
        pval = float(lb.loc[lag, 'lb_pvalue']) if lag in lb.index else np.nan
        stat = float(lb.loc[lag, 'lb_stat']) if lag in lb.index else np.nan
        verdict = "нет значимой автокорреляции" if (not np.isnan(pval) and pval >= 0.05) else "есть признаки автокорреляции"
        lines.append(f"  Ljung–Box lag={lag}: stat={stat:.3f}, p-value={pval:.4f} → {verdict}")
    lines.append("")
    lines.append("См. файлы: returns_timeseries.png, acf_pacf.png, ljungbox_results.csv")
    with open(out_concl, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Готово.")
    print(f"График ряд+гист: {out_ts}")
    print(f"ACF/PACF: {out_correlogram}")
    print(f"Ljung–Box: {out_lb}")
    print(f"Выводы: {out_concl}")


if __name__ == "__main__":
    main()


