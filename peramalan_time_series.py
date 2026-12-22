"""Peramalan jumlah penumpang pesawat bulanan (1949-1960).
Kebutuhan : pip install pandas numpy matplotlib statsmodels
Jalankan  : letakkan airline-passengers.csv satu folder dengan file ini.
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt, ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
warnings.filterwarnings("ignore")

# 1. Data
df = pd.read_csv("airline-passengers.csv", parse_dates=["Month"], index_col="Month")
y = df["Passengers"].asfreq("MS").astype(float)
train, test = y[:"1958-12"], y["1959-01":]
h = len(test)

def simpan(nama):
    plt.tight_layout(); plt.savefig(nama, dpi=150); plt.close()

# 2. Plot dan identifikasi pola
plt.figure(figsize=(9, 4)); plt.plot(y); plt.title("Penumpang pesawat bulanan (ribuan)")
simpan("g1_data.png")
dec = seasonal_decompose(y, model="multiplicative", period=12)
fig = dec.plot(); fig.set_size_inches(9, 7); simpan("g2_dekomposisi.png")

def adf(x):
    return adfuller(x.dropna())[1]
logy = np.log(y)
print("p-value ADF data asli          :", round(adf(y), 4))
print("p-value ADF log, diff 1 dan 12 :", round(adf(logy.diff().diff(12)), 4))
d = logy.diff().diff(12).dropna()
fig, ax = plt.subplots(2, 1, figsize=(9, 6))
plot_acf(d, lags=36, ax=ax[0]); plot_pacf(d, lags=36, ax=ax[1]); simpan("g3_acf_pacf.png")

# 3. Model (dilatih 1949-1958, diuji 1959-1960)
pred = {}
t = np.arange(len(y))
X1 = sm.add_constant(pd.DataFrame({"t": t}, index=y.index))
pred["Regresi linear"] = sm.OLS(train, X1.loc[train.index]).fit().predict(X1.loc[test.index])
# Regresi berganda: tren + dummy bulan, pada log (musiman multiplikatif)
bulan = pd.get_dummies(y.index.month, prefix="b", drop_first=True, dtype=float)
bulan.index = y.index
X2 = pd.concat([X1, bulan], axis=1)
m = sm.OLS(np.log(train), X2.loc[train.index]).fit()
pred["Regresi linear berganda"] = np.exp(m.predict(X2.loc[test.index]))

pred["Single ES"] = SimpleExpSmoothing(train, initialization_method="estimated").fit().forecast(h)
pred["Double ES (Holt)"] = Holt(train, initialization_method="estimated").fit().forecast(h)
hw = ExponentialSmoothing(train, trend="add", seasonal="mul", seasonal_periods=12, initialization_method="estimated").fit()
pred["Triple ES (Holt-Winters)"] = hw.forecast(h)

# Moving average sederhana dan berbobot (ramalan rekursif)
def moving_average(data, bobot, langkah):
    hist = list(data)
    for _ in range(langkah):
        hist.append(np.average(hist[-len(bobot):], weights=bobot))
    return pd.Series(hist[-langkah:], index=test.index)
pred["SMA (12)"] = moving_average(train, np.ones(12), h)
pred["WMA (12)"] = moving_average(train, np.arange(1, 13), h)

for nama, order in [("AR(12)", (12, 0, 0)), ("MA(12)", (0, 0, 12)),
                    ("ARMA(2,2)", (2, 0, 2)), ("ARIMA(2,1,2)", (2, 1, 2))]:
    pred[nama] = ARIMA(train, order=order).fit().forecast(h)

def sarima(data):
    return ARIMA(np.log(data), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit()
fit_s = sarima(train)
pred["SARIMA(0,1,1)(0,1,1)12"] = np.exp(fit_s.forecast(h))

# 4. Evaluasi
rows = []
for nama, p in pred.items():
    e = test.values - np.asarray(p)
    rows.append((nama, np.abs(e).mean(), np.sqrt((e**2).mean()),
                 (np.abs(e) / test.values).mean() * 100))
hasil = pd.DataFrame(rows, columns=["Metode", "MAE", "RMSE", "MAPE"]).sort_values("MAPE")
print(hasil.round(2).to_string(index=False))
hasil.to_csv("hasil_evaluasi.csv", index=False)

terbaik = hasil.Metode.iloc[0]
plt.figure(figsize=(9, 4)); plt.plot(y["1955":], label="Aktual", color="black")
for nama in hasil.Metode.iloc[:3]:
    plt.plot(test.index, np.asarray(pred[nama]), label=nama)
plt.legend(); plt.title("Tiga metode terbaik pada data uji"); simpan("g4_uji.png")

lb = acorr_ljungbox(fit_s.resid[13:], lags=[24])["lb_pvalue"].iloc[0]
print("Ljung-Box residual SARIMA, p-value:", round(lb, 4))

# 5. Ramalan 1961 dengan metode terbaik, dilatih ulang pada seluruh data
if terbaik.startswith("SARIMA"):
    masa = np.exp(sarima(y).forecast(12))
elif terbaik.startswith("Triple"):
    masa = ExponentialSmoothing(y, trend="add", seasonal="mul", seasonal_periods=12, initialization_method="estimated").fit().forecast(12)
elif terbaik == "Regresi linear berganda":
    idx = pd.date_range("1961-01-01", periods=12, freq="MS")
    Xf = pd.DataFrame(0.0, index=idx, columns=X2.columns)
    Xf["const"] = 1; Xf["t"] = np.arange(len(y), len(y) + 12)
    for i in range(2, 13):
        Xf[f"b_{i}"] = (idx.month == i).astype(float)
    masa = np.exp(sm.OLS(np.log(y), X2).fit().predict(Xf))
else:
    raise SystemExit("Tambahkan ramalan untuk " + terbaik)
print("Metode terbaik:", terbaik); print(masa.round(0).to_string())
masa.rename("Ramalan").round(1).to_csv("ramalan_1961.csv")
plt.figure(figsize=(9, 4)); plt.plot(y, label="Aktual"); plt.plot(masa, label="Ramalan 1961")
plt.legend(); simpan("g5_ramalan.png")
