import json, numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from sir_rk4 import simulate_incidence, rk4_step, euler_step, rmse

st.set_page_config(page_title="SIR + RK4: COVID-19 Indonesia", layout="wide")
st.title("Simulasi Gelombang COVID-19 Indonesia: Model SIR + Runge-Kutta 4")
st.caption("TA-10 Pemodelan & Simulasi · Fadhly Muhammad Fachrezi (301240001) · Data: Our World in Data · RK4 ditulis manual (tanpa scipy.integrate)")

@st.cache_data
def load():
    d = pd.read_csv("indonesia_covid.csv", parse_dates=["date"])
    return d, json.load(open("params.json"))
df, P = load()

st.sidebar.header("Jendela data")
c1, c2 = st.sidebar.columns(2)
start = c1.date_input("Mulai", pd.Timestamp(P["start"]), min_value=pd.Timestamp("2020-06-01"), max_value=pd.Timestamp("2023-12-31"))
end = c2.date_input("Akhir", pd.Timestamp(P["end"]), min_value=pd.Timestamp("2020-06-02"), max_value=pd.Timestamp("2024-07-31"))
w = df[(df.date >= pd.Timestamp(start)) & (df.date <= pd.Timestamp(end))].dropna(subset=["new_cases_smoothed"]).reset_index(drop=True)
if len(w) < 20:
    st.error("Jendela terlalu pendek (minimal 20 hari bertanggal valid)."); st.stop()
obs = w.new_cases_smoothed.values; days = len(w) - 1; c0 = float(obs[0])
obs_cum = (w.total_cases - w.total_cases.iloc[0]).values

st.sidebar.header("Parameter model")
beta = st.sidebar.slider("β (laju penularan /hari)", 0.01, 1.0, float(round(P["beta"], 3)), 0.001)
gamma = st.sidebar.slider("γ (laju kesembuhan /hari)", 0.05, 0.6, float(P["gamma"]), 0.005)
N = st.sidebar.slider("N efektif (juta)", 0.5, 30.0, float(round(P["N_eff"] / 1e6, 2)), 0.05) * 1e6
st.sidebar.header("Solver")
method = st.sidebar.radio("Metode", ["RK4", "Euler", "Keduanya"], horizontal=True)
h = st.sidebar.select_slider("Step size h (hari)", options=[0.25, 0.5, 1, 2, 5, 10], value=1)
st.sidebar.caption(f"Parameter tuning terbaik (jendela default): β={P['beta']:.3f}, γ={P['gamma']}, N={P['N_eff']/1e6:.2f} jt")

def run(step):
    return simulate_incidence((beta, gamma, N), days, float(h), c0, step)
steps = {"RK4": rk4_step, "Euler": euler_step}
chosen = ["RK4", "Euler"] if method == "Keduanya" else [method]
res = {m: run(steps[m]) for m in chosen}

m = st.columns(4)
m[0].metric("R0 = β/γ", f"{beta/gamma:.2f}")
m[1].metric("Masa menular 1/γ", f"{1/gamma:.1f} hari")
first = chosen[0]
m[2].metric(f"RMSE harian ({first})", f"{rmse(res[first][1], obs):,.0f}")
m[3].metric(f"RMSE kumulatif ({first})", f"{rmse(res[first][2], obs_cum):,.0f}")

col = {"RK4": "tab:blue", "Euler": "tab:red"}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
ax[0].scatter(w.date, obs, s=12, c="k", label="Data (rata-rata 7 hari)")
ax[1].scatter(w.date, obs_cum / 1e6, s=12, c="k", label="Data")
for k, (t, inc, cum, _) in res.items():
    ax[0].plot(w.date, inc, color=col[k], lw=2, label=f"{k} (h={h})")
    ax[1].plot(w.date, cum / 1e6, color=col[k], lw=2, label=f"{k} (h={h})")
ax[0].set_title("Kasus baru harian"); ax[1].set_title("Kasus kumulatif (juta)")
for a in ax: a.grid(alpha=.3); a.legend(); a.tick_params(axis="x", rotation=30)
st.pyplot(fig)

if method == "Keduanya":
    st.info("Bandingkan keduanya: untuk h besar (mis. 5–10 hari) Euler menyimpang jauh, sedangkan RK4 tetap mendekati solusi sebenarnya.")
    st.table(pd.DataFrame({k: {"RMSE harian": round(rmse(v[1], obs)), "RMSE kumulatif": round(rmse(v[2], obs_cum)),
                               "Puncak (kasus/hari)": round(v[1].max())} for k, v in res.items()}))

with st.expander("Tentang model"):
    st.markdown("""
**SIR** (fraksi populasi efektif): ds/dt = −β·s·i, di/dt = β·s·i − γ·i, dr/dt = γ·i. Kasus baru harian = β·s·i·N.
Kondisi awal dipecahkan agar kasus harian model di hari pertama sama dengan data. N efektif ≠ populasi nasional
(kasus terkonfirmasi hanya sebagian infeksi; ada kekebalan & pembatasan). γ ≈ 0,2 adalah asumsi epidemiologis
karena data tidak mampu mengidentifikasi γ. β dianggap konstan, sehingga efek PPKM tidak tertangkap.
""")
