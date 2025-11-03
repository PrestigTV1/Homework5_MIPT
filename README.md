# Математические методы и основы статистики 2025 ДЗ5 Аналитика нефти и курса USD/RUB — dz1..dz4

Этот репозиторий содержит 4 задания (dz1..dz4) с воспроизводимыми скриптами: стационарность нефти, регрессии USD/RUB на нефть (в уровнях и лог-лог), а также автокорреляция лог-доходностей нефти. Ниже — краткое описание, как запускать, и ключевые фрагменты кода.

## Зависимости и запуск

- Python 3.9+
- Установка зависимостей (если нужно):
```bash
python3 -m pip install --user yfinance pandas numpy matplotlib statsmodels
```

Запуск каждого задания:
```bash
# dz1 — стационарность нефти
python3 dz1/check_oil_stationarity.py

# dz2 — регрессия в уровнях USD/RUB ~ Brent
python3 dz2/task2_usd_rub_oil_regression.py

# dz3 — лог-лог регрессия log(USD/RUB) ~ log(Brent)
python3 dz3/task3_loglog_regression.py

# dz4 — автокорреляция лог-доходностей нефти
python3 dz4/task4_autocorr_oil_logreturns.py
```

---

## Задача 1. Проверьте на стационарность ряд цены на нефть 
- Загружаем 10 лет дневных данных, тесты ADF и KPSS, графики исходного ряда и преобразований (первая разность, лог-первая разность).
- Сохраняемые файлы: `oil_price_original.png`, `oil_price_first_diff.png`, `oil_price_log_diff.png`.

Ключевые фрагменты:
```python
# Даты и загрузка
start_date = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
end_date = pd.Timestamp.today().strftime('%Y-%m-%d')
oil_data = yf.download("BZ=F", start=start_date, end=end_date, interval="1d", progress=False)
prices = oil_data['Close']

# Тесты стационарности
adf_result_original = adf_test(prices, "Исходный ряд цен")
kpss_result_original = kpss_test(prices, "Исходный ряд цен")

# Первая разность и лог-первая разность
prices_diff = prices.diff().dropna()
prices_log_diff = np.log(prices).diff().dropna()
```

---

## Задача 2. Постройте линейную регрессию курса доллара США к рублю ( https://finance.yahoo.com/quote/RUB%3DX/ ) по цене на нефть и проверьте значимость параметров.
- Цель: сравнить с log-log (задача 3). Строим OLS в уровнях, сохраняем отчёт, scatter и диагностику остатков.
- Сохраняемые файлы: `regression_summary_levels.txt`, `scatter_levels_usd_rub_vs_oil.png`, `residuals_levels.png`, `conclusions_ru_levels.txt`.

Ключевые фрагменты:
```python
# Подготовка и модель уровней
merged = pd.concat([usd_rub, brent], axis=1, join="inner").dropna()
merged.columns = ["USD_RUB", "BRENT"]
X = sm.add_constant(merged["BRENT"], has_constant="add")
model = sm.OLS(merged["USD_RUB"], X).fit()

# Метрики и выводы (файл conclusions_ru_levels.txt)
dw = sm.stats.stattools.durbin_watson(model.resid)
r2 = model.rsquared
beta0 = model.params["const"]
beta1 = model.params["BRENT"]
```

---

## Задача 3. Постройте линейную регрессию логарифма курса доллара США к рублю к логарифму цене на нефть и проверьте значимость параметров.
- Логарифмируем уровни, оцениваем OLS, сохраняем отчёт, scatter и диагностику.
- Сохраняемые файлы: `task3_summary.txt`, `task3_scatter_loglog.png`, `task3_residuals.png`.

Ключевые фрагменты:
```python
# Лог-преобразования и модель
data = pd.concat([usd_rub, brent], axis=1, join="inner").dropna()
data.columns = ["USD_RUB", "BRENT"]
data = data[(data["USD_RUB"] > 0) & (data["BRENT"] > 0)]
X = sm.add_constant(np.log(data["BRENT"]), has_constant="add")
model = sm.OLS(np.log(data["USD_RUB"]), X).fit()

# Интерпретация beta1 — эластичность
# +1% к нефти → ~ beta1 % к USD/RUB
```

---

## Задача 4. Исследуйте автокорреляцию лог-приростов цены на нефть. 
- Строим лог-доходности r_t = Δlog(Price), анализируем ACF, PACF, Ljung–Box.
- Сохраняемые файлы: `returns_timeseries.png`, `acf_pacf.png`, `ljungbox_results.csv`, `conclusions_ru.txt`.

Ключевые фрагменты:
```python
# Лог-доходности
returns = np.log(price).diff().dropna()

# Коррелограммы
plot_acf(returns, lags=40, alpha=0.05)
plot_pacf(returns, lags=40, alpha=0.05)

# Ljung–Box на отсутствие автокорреляции
acorr = acorr_ljungbox(returns, lags=[5, 10, 20, 40], return_df=True)
acorr.to_csv("ljungbox_results.csv")
```

---

## Сравнение задач 2 и 3
- Задача 2 (уровни): чувствительность в уровнях; коэффициент beta1 имеет размерность "руб./барр.".
- Задача 3 (лог-лог): эластичность; beta1 — %‑изменение курса при 1% изменении нефти.
- В наших данных лог-лог модель даёт значимый коэффициент, но низкий R² → слабая предсказательная сила одной нефти.

## Примечания
- Скрипты сохраняют графики и отчёты в соответствующих папках dz1..dz4 и не открывают окна автоматически (без `plt.show()`).
- Для интерактивного показа можно добавить `plt.show()` или реализовать флаг `--show`.

