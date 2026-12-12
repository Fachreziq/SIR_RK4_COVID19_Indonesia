# TA-10: Simulasi COVID-19 Indonesia (SIR + RK4)
Fadhly Muhammad Fachrezi · 301240001 · Kelas 5A · Pemodelan dan Simulasi

- `TA10_SIR_RK4_COVID19_Indonesia.ipynb` – notebook lengkap (loading data, RK4 manual, validasi, tuning, hasil)
- `sir_rk4.py` – RK4/Euler/SIR sebagai modul (dipakai app)
- `app.py` – aplikasi web Streamlit; `requirements.txt`, `params.json`, `indonesia_covid.csv` – pendukung app
- `Laporan_TA10_...docx` – laporan step by step
- `figs/` – grafik hasil

Jalankan lokal: `pip install -r requirements.txt && streamlit run app.py`
Deploy: share.streamlit.io -> New app -> pilih repo GitHub -> main file `app.py`.
