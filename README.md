# Ramalan Jumlah Penumpang Pesawat

Tugas peramalan time series: jumlah penumpang pesawat internasional bulanan (ribuan), 1949–1960.

## Pola data
Trend naik dan musiman 12 bulan (multiplikatif). Siklis tidak terlihat jelas.

## Hasil pada data uji 1959–1960
| Metode | MAPE |
|---|---|
| Holt-Winters (Triple ES) | 6,39% |
| SARIMA(0,1,1)(0,1,1)12 | 8,52% |
| Regresi linear berganda | 9,94% |

## Cara menjalankan
```
python -m pip install pandas numpy matplotlib statsmodels
python peramalan_time_series.py
```

## Sumber data
https://github.com/jbrownlee/Datasets
