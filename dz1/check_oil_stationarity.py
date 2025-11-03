"""
Анализ стационарности ряда цен на нефть Brent Crude Oil Futures (BZ=F)
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
try:
    from IPython.display import display
    _has_display = True
except Exception:
    display = None
    _has_display = False
import warnings
warnings.filterwarnings('ignore')

def adf_test(series, title="Временной ряд"):
    """
    Augmented Dickey-Fuller тест на стационарность
    H0: ряд нестационарен (есть единичный корень)
    H1: ряд стационарен
    """
    print(f"\n{'='*60}")
    print(f"Augmented Dickey-Fuller Test: {title}")
    print(f"{'='*60}")
    
    result = adfuller(series.dropna(), autolag='AIC')
    
    print(f'ADF Statistic: {result[0]:.6f}')
    print(f'p-value: {result[1]:.6f}')
    print(f'Количество лагов: {result[2]}')
    print(f'Количество наблюдений: {result[3]}')
    print(f'Критические значения:')
    for key, value in result[4].items():
        print(f'\t{key}: {value:.6f}')
    
    if result[1] <= 0.05:
        print(f'\n✓ Результат: Ряд СТАЦИОНАРЕН (p-value = {result[1]:.4f} <= 0.05)')
        print('  Отвергаем H0: ряд не содержит единичный корень')
    else:
        print(f'\n✗ Результат: Ряд НЕСТАЦИОНАРЕН (p-value = {result[1]:.4f} > 0.05)')
        print('  Не отвергаем H0: ряд содержит единичный корень')
    
    return result

def kpss_test(series, title="Временной ряд"):
    """
    KPSS тест на стационарность
    H0: ряд стационарен
    H1: ряд нестационарен (есть единичный корень или детерминированный тренд)
    """
    print(f"\n{'='*60}")
    print(f"KPSS Test: {title}")
    print(f"{'='*60}")
    
    result = kpss(series.dropna(), regression='ct', nlags='auto')
    
    print(f'KPSS Statistic: {result[0]:.6f}')
    print(f'p-value: {result[1]:.6f}')
    print(f'Количество лагов: {result[2]}')
    print(f'Критические значения:')
    for key, value in result[3].items():
        print(f'\t{key}: {value:.6f}')
    
    if result[1] >= 0.05:
        print(f'\n✓ Результат: Ряд СТАЦИОНАРЕН (p-value = {result[1]:.4f} >= 0.05)')
        print('  Не отвергаем H0: ряд стационарен')
    else:
        print(f'\n✗ Результат: Ряд НЕСТАЦИОНАРЕН (p-value = {result[1]:.4f} < 0.05)')
        print('  Отвергаем H0: ряд содержит единичный корень или тренд')
    
    return result

def plot_time_series(data, title="Временной ряд"):
    """Визуализация временного ряда"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # Исходный ряд
    axes[0, 0].plot(data.index, data.values, linewidth=1)
    axes[0, 0].set_title('Исходный временной ряд')
    axes[0, 0].set_xlabel('Дата')
    axes[0, 0].set_ylabel('Цена')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Гистограмма распределения
    axes[0, 1].hist(data.dropna(), bins=50, edgecolor='black', alpha=0.7)
    axes[0, 1].set_title('Распределение значений')
    axes[0, 1].set_xlabel('Цена')
    axes[0, 1].set_ylabel('Частота')
    axes[0, 1].grid(True, alpha=0.3)
    
    # ACF
    plot_acf(data.dropna(), lags=40, ax=axes[1, 0], alpha=0.05)
    axes[1, 0].set_title('Автокорреляционная функция (ACF)')
    
    # PACF
    plot_pacf(data.dropna(), lags=40, ax=axes[1, 1], alpha=0.05)
    axes[1, 1].set_title('Частичная автокорреляционная функция (PACF)')
    
    plt.tight_layout()
    return fig

def main():
    print("Загрузка данных о ценах на нефть Brent Crude Oil Futures (BZ=F)...")
    print("="*60)
    
    # Загрузка данных по датам
    ticker = "BZ=F"
    start_date = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
    end_date = pd.Timestamp.today().strftime('%Y-%m-%d')
    oil_data = yf.download(ticker, start=start_date, end=end_date, interval="1d", progress=False)
    
    if oil_data.empty:
        print("Ошибка: Не удалось загрузить данные")
        return
    
    # Показать первые строки
    if _has_display:
        display(oil_data.head())
    else:
        print(oil_data.head())

    # Используем цену закрытия
    prices = oil_data['Close']
    
    print(f"\nДанные загружены успешно!")
    print(f"Период: {prices.index[0].strftime('%Y-%m-%d')} - {prices.index[-1].strftime('%Y-%m-%d')}")
    print(f"Количество наблюдений: {len(prices)}")
    print(f"\nБазовая статистика:")
    print(prices.describe())
    
    # Визуализация исходного ряда
    print("\nСоздание графиков...")
    fig1 = plot_time_series(prices, "Brent Crude Oil Futures - Исходный ряд")
    fig1.savefig('oil_price_original.png', dpi=300, bbox_inches='tight')
    print("График сохранен: oil_price_original.png")
    
    # Тесты на стационарность исходного ряда
    print("\n" + "="*60)
    print("АНАЛИЗ СТАЦИОНАРНОСТИ ИСХОДНОГО РЯДА")
    print("="*60)
    
    adf_result_original = adf_test(prices, "Исходный ряд цен")
    kpss_result_original = kpss_test(prices, "Исходный ряд цен")
    
    # Преобразование: первая разность (дифференцирование)
    prices_diff = prices.diff().dropna()
    
    if len(prices_diff) > 0:
        print("\n" + "="*60)
        print("АНАЛИЗ СТАЦИОНАРНОСТИ ПЕРВОЙ РАЗНОСТИ (Δy = y_t - y_{t-1})")
        print("="*60)
        
        # Визуализация первой разности
        fig2 = plot_time_series(prices_diff, "Brent Crude Oil Futures - Первая разность")
        fig2.savefig('oil_price_first_diff.png', dpi=300, bbox_inches='tight')
        print("График сохранен: oil_price_first_diff.png")
        
        adf_result_diff = adf_test(prices_diff, "Первая разность")
        kpss_result_diff = kpss_test(prices_diff, "Первая разность")
    
    # Преобразование: логарифмическая первая разность (процентное изменение)
    prices_log = np.log(prices)
    prices_log_diff = prices_log.diff().dropna()
    
    if len(prices_log_diff) > 0:
        print("\n" + "="*60)
        print("АНАЛИЗ СТАЦИОНАРНОСТИ ЛОГАРИФМИЧЕСКОЙ ПЕРВОЙ РАЗНОСТИ")
        print("(процентное изменение: Δlog(y) ≈ процентное изменение)")
        print("="*60)
        
        # Визуализация логарифмической первой разности
        fig3 = plot_time_series(prices_log_diff, "Brent Crude Oil Futures - Логарифмическая первая разность")
        fig3.savefig('oil_price_log_diff.png', dpi=300, bbox_inches='tight')
        print("График сохранен: oil_price_log_diff.png")
        
        adf_result_log_diff = adf_test(prices_log_diff, "Логарифмическая первая разность")
        kpss_result_log_diff = kpss_test(prices_log_diff, "Логарифмическая первая разность")
    
    # Итоговое заключение
    print("\n" + "="*60)
    print("ИТОГОВОЕ ЗАКЛЮЧЕНИЕ")
    print("="*60)
    
    # Проверяем результаты тестов
    original_stationary_adf = adf_result_original[1] <= 0.05
    original_stationary_kpss = kpss_result_original[1] >= 0.05
    
    print(f"\nИсходный ряд:")
    print(f"  ADF тест: {'СТАЦИОНАРЕН' if original_stationary_adf else 'НЕСТАЦИОНАРЕН'}")
    print(f"  KPSS тест: {'СТАЦИОНАРЕН' if original_stationary_kpss else 'НЕСТАЦИОНАРЕН'}")
    
    if original_stationary_adf and original_stationary_kpss:
        print(f"\n✓ Ряд СТАЦИОНАРЕН по обоим тестам")
    elif not original_stationary_adf and not original_stationary_kpss:
        print(f"\n✗ Ряд НЕСТАЦИОНАРЕН по обоим тестам")
        print(f"  Рекомендуется использовать первую разность или логарифмическую первую разность")
        
        if len(prices_diff) > 0:
            diff_stationary_adf = adf_result_diff[1] <= 0.05
            diff_stationary_kpss = kpss_result_diff[1] >= 0.05
            print(f"\nПервая разность:")
            print(f"  ADF тест: {'СТАЦИОНАРЕН' if diff_stationary_adf else 'НЕСТАЦИОНАРЕН'}")
            print(f"  KPSS тест: {'СТАЦИОНАРЕН' if diff_stationary_kpss else 'НЕСТАЦИОНАРЕН'}")
        
        if len(prices_log_diff) > 0:
            log_diff_stationary_adf = adf_result_log_diff[1] <= 0.05
            log_diff_stationary_kpss = kpss_result_log_diff[1] >= 0.05
            print(f"\nЛогарифмическая первая разность:")
            print(f"  ADF тест: {'СТАЦИОНАРЕН' if log_diff_stationary_adf else 'НЕСТАЦИОНАРЕН'}")
            print(f"  KPSS тест: {'СТАЦИОНАРЕН' if log_diff_stationary_kpss else 'НЕСТАЦИОНАРЕН'}")
    else:
        print(f"\n⚠ Противоречивые результаты тестов - требуется дополнительный анализ")
    
    print("\n" + "="*60)
    print("Анализ завершен!")
    print("="*60)
    
    plt.show()

if __name__ == "__main__":
    main()

