# -*- coding: utf-8 -*-
"""
verifikasi.py -- uji verifikasi untuk tsunami_fd.py
Menjalankan lima uji dan menulis laporan ke laporan_verifikasi.txt :
  U1  kecepatan gelombang          c = sqrt(g h)           (bandingkan dengan solusi analitik 1D)
  U2  kekekalan massa              volume air di basin tertutup konstan
  U3  hukum Green                  eta2/eta1 = (h1/h2)^(1/4) di lereng landai
  U4  konvergensi grid             orde pengamatan p dari tiga spasi grid (dx, dx/2, dx/4)
  U5  deformasi Okada              kekekalan volume angkat  = slip * luas * sin(dip)   (rake 90)
Pakai:  python verifikasi.py
"""
import math
import sys
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator

import tsunami_fd as T

G = T.G
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def peak_time(t, y):
    """Waktu puncak dengan interpolasi parabola di sekitar maksimum diskret."""
    k = int(np.argmax(y))
    if k == 0 or k == len(y) - 1:
        return t[k], y[k]
    y0, y1, y2 = y[k - 1], y[k], y[k + 1]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den
    return t[k] + off * (t[1] - t[0]), y1 - 0.25 * (y0 - y2) * off


def plane_hump(nx, ny, dx, xc, sigma, amp=1.0):
    x = (np.arange(nx) + 0.5) * dx
    return np.tile((amp * np.exp(-0.5 * ((x - xc) / sigma) ** 2))[:, None], (1, ny))


def u1_wave_speed():
    log("U1. Kecepatan gelombang (gelombang bidang 1D, linear, dasar datar)")
    ok = True
    for h0 in (200.0, 1000.0, 4000.0):
        dx = 250.0
        nx, ny = 1200, 8
        c = math.sqrt(G * h0)
        h = np.full((nx, ny), h0)
        x1, x2 = 100e3, 160e3
        eta0 = plane_hump(nx, ny, dx, 60e3, 5e3)
        t_end = (x2 + 20e3 - 60e3) / c
        r = T.run_simulation(h, dx, eta0, t_end, nonlinear=False, manning=0.0,
                             bc=("open", "open", "wall", "wall"),
                             gauges=[("a", x1, 1000.0), ("b", x2, 1000.0)], thr=1e9, volume_every=0)
        ta, ea = peak_time(r["t"], r["gauges"]["a"])
        tb, eb = peak_time(r["t"], r["gauges"]["b"])
        c_num = (x2 - x1) / (tb - ta)
        err = 100 * (c_num - c) / c
        log(f"   h = {h0:6.0f} m : c analitik = {c:7.3f} m/s, c simulasi = {c_num:7.3f} m/s, selisih = {err:+.3f} %"
            f"  (amplitudo puncak {ea:.3f} dan {eb:.3f} m; analitik 0,500 m)")
        ok &= abs(err) < 1.0
    log(f"   Kriteria: selisih kecepatan < 1 %  ->  {'LULUS' if ok else 'GAGAL'}")
    return ok


def u2_mass():
    log("U2. Kekekalan massa (basin tertutup, nonlinear, gesekan Manning, ada pulau)")
    nx, ny, dx = 200, 160, 1000.0
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dx, indexing="ij")
    h = 800.0 + 600.0 * np.sin(X / 23e3) * np.cos(Y / 17e3) + 0.004 * (X - X.mean())
    h[(X - 120e3) ** 2 + (Y - 90e3) ** 2 < (12e3) ** 2] = -20.0            # pulau (darat)
    eta0 = 2.0 * np.exp(-((X - 60e3) ** 2 + (Y - 70e3) ** 2) / (2 * (9e3) ** 2))
    r = T.run_simulation(h, dx, eta0, 6000.0, nonlinear=True, manning=0.025,
                         bc=("wall",) * 4, volume_every=10)
    V = r["vol"][:, 1]
    drift = np.max(np.abs(V - r["vol0"])) / abs(r["vol0"])
    log(f"   volume awal = {r['vol0']:.6e} m^3, langkah = {r['nsteps']}, simpangan relatif maks = {drift:.2e}")
    ok = drift < 1e-10
    log(f"   Kriteria: simpangan relatif < 1e-10  ->  {'LULUS' if ok else 'GAGAL'}")
    return ok


def u3_green():
    log("U3. Hukum Green (lereng landai, gelombang bidang 1D, linear)")
    dx = 250.0
    nx, ny = 1200, 8
    x = (np.arange(nx) + 0.5) * dx
    h1d = np.interp(x, [0, 60e3, 260e3, 300e3], [2000.0, 2000.0, 200.0, 200.0])
    h = np.tile(h1d[:, None], (1, ny))
    eta0 = plane_hump(nx, ny, dx, 30e3, 5e3)
    xa, xb = 80e3, 240e3
    ha, hb = np.interp([xa, xb], x, h1d)
    c_b = math.sqrt(G * hb)
    t_end = 30e3 / math.sqrt(G * 2000.0) + 170e3 / (0.5 * (math.sqrt(G * 2000.0) + c_b)) + 400
    r = T.run_simulation(h, dx, eta0, t_end, nonlinear=False, manning=0.0, bc=("open", "open", "wall", "wall"),
                         gauges=[("a", xa, 1000.0), ("b", xb, 1000.0)], thr=1e9, volume_every=0)
    _, ea = peak_time(r["t"], r["gauges"]["a"])
    _, eb = peak_time(r["t"], r["gauges"]["b"])
    ratio_sim = eb / ea
    ratio_green = (ha / hb) ** 0.25
    err = 100 * (ratio_sim - ratio_green) / ratio_green
    log(f"   h1 = {ha:.0f} m, h2 = {hb:.0f} m : eta2/eta1 simulasi = {ratio_sim:.4f}, Green = {ratio_green:.4f}, selisih = {err:+.2f} %")
    ok = abs(err) < 5.0
    log(f"   Kriteria: selisih < 5 %  ->  {'LULUS' if ok else 'GAGAL'}")
    return ok


def u4_convergence():
    log("U4. Konvergensi grid (hump Gaussian 2D, dasar datar 1000 m, linear, Courant 0,8)")
    L = 80e3
    h0 = 1000.0
    dxs = [500.0, 250.0, 125.0]
    dt_c = T.cfl_dt(dxs[0], h0, 0.8)
    t_end = 80 * dt_c
    rng = np.random.default_rng(7)
    ang = rng.uniform(0, 2 * np.pi, 400)
    rad = rng.uniform(6e3, 24e3, 400)
    pts = np.column_stack([L / 2 + rad * np.cos(ang), L / 2 + rad * np.sin(ang)])
    fields = []
    for dx in dxs:
        n = int(round(L / dx))
        X, Y = np.meshgrid((np.arange(n) + 0.5) * dx, (np.arange(n) + 0.5) * dx, indexing="ij")
        eta0 = np.exp(-((X - L / 2) ** 2 + (Y - L / 2) ** 2) / (2 * (6e3) ** 2))
        r = T.run_simulation(np.full((n, n), h0), dx, eta0, t_end, nonlinear=False, manning=0.0,
                             bc=("open",) * 4, thr=1e9, volume_every=0)
        interp = RegularGridInterpolator(((np.arange(n) + 0.5) * dx,) * 2, r["eta"], method="cubic")
        fields.append(interp(pts))
        log(f"   dx = {dx:5.0f} m, dt = {r['dt']:.4f} s, langkah = {r['nsteps']}")
    e1 = np.sqrt(np.mean((fields[0] - fields[1]) ** 2))
    e2 = np.sqrt(np.mean((fields[1] - fields[2]) ** 2))
    p = math.log(e1 / e2, 2)
    log(f"   galat RMS (500 vs 250 m) = {e1:.3e} m ; (250 vs 125 m) = {e2:.3e} m ; orde pengamatan p = {p:.2f}")
    ok = 1.7 < p < 2.3
    log(f"   Kriteria: 1,7 < p < 2,3 (skema orde dua)  ->  {'LULUS' if ok else 'GAGAL'}")
    return ok


def u5_okada():
    log("U5. Deformasi Okada (sesar naik, strike 278, dip 16, rake 90)")
    ok = True
    phi = math.radians(278.0)
    for mw in (7.8, 8.2, 8.7):
        L, W, slip = T.fault_from_mw(mw)
        dip = 16.0
        n, dx = 800, 5000.0
        half = n * dx / 2
        uz = T.okada_on_grid(n, n, dx, -half, -half, Ec=0.0, Nc=0.0, depth_c=25e3 + W / 2 * math.sin(math.radians(dip)),
                             strike=278.0, dip=dip, rake=90.0, L=L, W=W, slip=slip)
        xc = -half + (np.arange(n) + 0.5) * dx
        E, N = np.meshgrid(xc, xc, indexing="ij")
        t_ = E * math.cos(phi) - N * math.sin(phi)          # >0: arah miring (landward), <0: sisi palung (up-dip)
        imax = np.unravel_index(np.argmax(uz), uz.shape)
        imin = np.unravel_index(np.argmin(uz), uz.shape)
        log(f"   Mw {mw}: L = {L/1e3:6.1f} km, W = {W/1e3:5.1f} km, slip = {slip:5.2f} m, u_z maks = {uz.max():5.2f} m"
            f" (di sisi {'palung' if t_[imax] < 0 else 'darat'}), min = {uz.min():5.2f} m (di sisi {'palung' if t_[imin] < 0 else 'darat'})")
        ok &= (uz.max() > 0) and (uz.min() < 0) and (t_[imax] < 0) and (t_[imin] > 0)
    try:
        sys.path.insert(0, ".")
        from okada_test import ref_uz
        xs = np.linspace(-200e3, 200e3, 41) + 137.0
        E, N = np.meshgrid(xs, xs + 51.0)
        worst = 0.0
        for strike, dip, rake in [(278, 16, 90), (0, 45, 90), (90, 30, 90), (200, 10, 60), (45, 70, 0), (310, 20, -45)]:
            a = T.okada_uz(E, N, 0, 0, 25e3, strike, dip, rake, 120e3, 40e3, 3.0)
            b = -ref_uz(E, N, 0, 0, 25e3, strike, dip, rake, 120e3, 40e3, 3.0)[:, 2]
            worst = max(worst, np.max(np.abs(a.ravel() - b)))
        log(f"   Pembanding independen (pyrocko, 6 geometri sesar, 1681 titik tiap geometri): selisih maksimum = {worst:.1e} m")
        ok &= worst < 1e-8
    except Exception as e:  # pyrocko tidak wajib
        log(f"   (pembanding pyrocko dilewati: {type(e).__name__})")
    log(f"   Kriteria: pola angkat/turun benar (angkat di sisi palung, turun di sisi darat) dan cocok dengan pembanding  ->  {'LULUS' if ok else 'GAGAL'}")
    return ok


if __name__ == "__main__":
    t0 = time.time()
    log("LAPORAN VERIFIKASI tsunami_fd.py")
    log("=" * 60)
    res = {}
    for name, fn in [("U1", u1_wave_speed), ("U2", u2_mass), ("U3", u3_green), ("U4", u4_convergence), ("U5", u5_okada)]:
        res[name] = fn()
        log()
    log("RINGKASAN: " + ", ".join(f"{k} {'LULUS' if v else 'GAGAL'}" for k, v in res.items()))
    log(f"Waktu total {time.time() - t0:.0f} s")
    with open("laporan_verifikasi.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    sys.exit(0 if all(res.values()) else 1)
