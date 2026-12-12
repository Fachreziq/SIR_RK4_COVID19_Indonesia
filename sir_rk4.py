"""Modul inti TA-10: SIR + RK4 manual (tanpa scipy.integrate)."""
import numpy as np


def model_sir(t, y, beta, gamma):
    """SIR dalam fraksi populasi efektif: y = [s, i, r]."""
    s, i, r = y
    ds = -beta * s * i
    di = beta * s * i - gamma * i
    dr = gamma * i
    return np.array([ds, di, dr])


def rk4_step(f, t, y, h, *args):
    k1 = f(t, y, *args)
    k2 = f(t + h / 2, y + h / 2 * k1, *args)
    k3 = f(t + h / 2, y + h / 2 * k2, *args)
    k4 = f(t + h, y + h * k3, *args)
    return y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def euler_step(f, t, y, h, *args):
    return y + h * f(t, y, *args)


def solver(f, y0, t_end, h, args=(), step=rk4_step):
    """Integrasi dari t=0 sampai t_end dengan langkah h."""
    n = int(round(t_end / h))
    t = np.linspace(0, n * h, n + 1)
    y = np.zeros((n + 1, len(y0)))
    y[0] = y0
    for k in range(n):
        y[k + 1] = step(f, t[k], y[k], h, *args)
    return t, y


def rk4_solver(f, y0, t_end, h, args=()):
    return solver(f, y0, t_end, h, args, rk4_step)


def euler_solver(f, y0, t_end, h, args=()):
    return solver(f, y0, t_end, h, args, euler_step)


def simulate_incidence(params, days, h=1.0, c0=None, step=rk4_step):
    """Kembalikan kasus baru harian (jumlah orang) pada t=0..days.
    params = (beta, gamma, N_eff). I0 dipecahkan dari beta*s0*i0*N = c0,
    R(0) = 0 di awal jendela."""
    beta, gamma, N = params
    a = c0 / (beta * N)                  # insidensi model di t=0 = data hari pertama
    i0 = (1 - np.sqrt(max(1 - 4 * a, 0.0))) / 2
    y0 = np.array([1 - i0, i0, 0.0])
    t, y = solver(model_sir, y0, days, h, (beta, gamma), step)
    inc = beta * y[:, 0] * y[:, 1] * N          # kasus baru per hari
    cum = (1 - y[:, 0]) * N - (1 - y0[0]) * N   # kasus kumulatif sejak t=0
    # ambil nilai di titik bulat (hari)
    idx = np.round(np.arange(0, days + 1) / h).astype(int)
    return t[idx], inc[idx], cum[idx], y[idx]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
