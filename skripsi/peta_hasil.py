"""
Luaran 2 dan 3: peta tinggi gelombang maksimum, peta waktu tiba, profil tinggi di garis pantai,
serta tabel tinggi dan waktu tiba di titik amat.

Cara pakai (setelah tsunami_fd.py selesai dan menulis folder hasil):
    python peta_hasil.py hasil_demo
    python peta_hasil.py hasil_demo --config contoh_config.json    # menandai titik amat di peta

Berkas masukan di folder hasil (ditulis oleh tsunami_fd.py):
    eta_max.npy, waktu_tiba_s.npy, eta_awal.npy, kedalaman.npy, titik_amat.csv, ringkasan.json

Berkas keluaran (di folder hasil/gambar):
    peta_eta_maks.png, peta_waktu_tiba.png, profil_pantai.png, deret_waktu_titik_amat.png,
    tabel_titik_amat.csv, ringkasan_luaran.txt

Susunan larik: indeks pertama = x (timur), indeks kedua = y (utara). Kedalaman positif di laut,
sel dengan kedalaman < 1 m dianggap darat (sama dengan tsunami_fd.py). Waktu tiba = -1 bila gelombang tidak mencapai ambang.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HMIN = 1.0  # kedalaman minimum sel basah (m), sama dengan min_depth di tsunami_fd.py


def baca(folder):
    d = {}
    for nama in ["eta_max", "waktu_tiba_s", "eta_awal", "kedalaman"]:
        d[nama] = np.load(os.path.join(folder, nama + ".npy"))
    with open(os.path.join(folder, "ringkasan.json"), encoding="utf-8") as f:
        d["ring"] = json.load(f)
    p = os.path.join(folder, "titik_amat.csv")
    d["amat"] = np.genfromtxt(p, delimiter=",", names=True) if os.path.exists(p) else None
    return d


def sumbu_km(nx, ny, dx, x0, y0):
    """Koordinat pusat sel (km) dan extent untuk imshow (kolom = x, baris = y)."""
    ext = [(x0) / 1e3, (x0 + nx * dx) / 1e3, (y0) / 1e3, (y0 + ny * dx) / 1e3]
    return ext


def sel_pantai(h):
    """Sel laut yang bertetangga (4 arah) dengan sel darat."""
    laut = h >= HMIN
    darat = ~laut
    tetangga_darat = np.zeros_like(laut)
    tetangga_darat[1:, :] |= darat[:-1, :]
    tetangga_darat[:-1, :] |= darat[1:, :]
    tetangga_darat[:, 1:] |= darat[:, :-1]
    tetangga_darat[:, :-1] |= darat[:, 1:]
    return laut & tetangga_darat


def peta(folder_gambar, d, x0, y0, titik):
    h, em, ta = d["kedalaman"], d["eta_max"], d["waktu_tiba_s"]
    nx, ny = h.shape
    dx = d["ring"]["dx_m"]
    ext = sumbu_km(nx, ny, dx, x0, y0)
    laut = h >= HMIN

    cmap = LinearSegmentedColormap.from_list(
        "tsu", ["#f7fbff", "#c6dbef", "#6baed6", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"])
    A = np.ma.masked_where(~laut, em).T
    vmax = max(1.0, float(np.nanpercentile(em[laut], 99.9))) if laut.any() else 1.0

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.imshow(np.where(laut, 0, 1).T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=2.2,
              interpolation="nearest")
    im = ax.imshow(A, origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    X = (x0 + (np.arange(nx) + 0.5) * dx) / 1e3
    Y = (y0 + (np.arange(ny) + 0.5) * dx) / 1e3
    ax.contour(X, Y, h.T, levels=[HMIN], colors="k", linewidths=0.8)
    ax.contour(X, Y, d["eta_awal"].T, levels=[0.5, 1.0, 2.0], colors="k", linewidths=0.5, linestyles="--")
    for nama, gx, gy in titik:
        ax.plot(gx / 1e3, gy / 1e3, "k^", ms=6)
        ax.annotate(nama, (gx / 1e3, gy / 1e3), textcoords="offset points", xytext=(4, 5), fontsize=8)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("Tinggi gelombang maksimum (m)")
    ax.set_xlabel("Timur, UTM 49S (km)")
    ax.set_ylabel("Utara, UTM 49S (km)")
    ax.set_title(f"Tinggi gelombang maksimum, Mw {d['ring']['Mw']}")
    fig.tight_layout()
    fig.savefig(os.path.join(folder_gambar, "peta_eta_maks.png"), dpi=160)
    plt.close(fig)

    # waktu tiba
    T = np.ma.masked_where((~laut) | (ta < 0), ta / 60.0).T
    tmax = float(np.nanmax(T)) if T.count() else 60.0
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.imshow(np.where(laut, 0, 1).T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=2.2,
              interpolation="nearest")
    im = ax.imshow(T, origin="lower", extent=ext, cmap="viridis_r", vmin=0, vmax=tmax, interpolation="nearest")
    tc = np.where((laut) & (ta >= 0), ta / 60.0, np.nan)
    langkah = 15 if tmax > 90 else 10 if tmax > 40 else 5
    niveau = np.arange(langkah, tmax, langkah)
    if len(niveau) and np.isfinite(tc).any():
        cs = ax.contour(X, Y, np.nan_to_num(tc, nan=1e9).T, levels=niveau, colors="w", linewidths=0.6)
        ax.clabel(cs, fmt="%d", fontsize=7)
    ax.contour(X, Y, h.T, levels=[HMIN], colors="k", linewidths=0.8)
    for nama, gx, gy in titik:
        ax.plot(gx / 1e3, gy / 1e3, "k^", ms=6)
        ax.annotate(nama, (gx / 1e3, gy / 1e3), textcoords="offset points", xytext=(4, 5), fontsize=8)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("Waktu tiba (menit), ambang " + str(d["ring"].get("threshold_m", 0.05)) + " m")
    ax.set_xlabel("Timur, UTM 49S (km)")
    ax.set_ylabel("Utara, UTM 49S (km)")
    ax.set_title(f"Waktu tiba tsunami, Mw {d['ring']['Mw']}")
    fig.tight_layout()
    fig.savefig(os.path.join(folder_gambar, "peta_waktu_tiba.png"), dpi=160)
    plt.close(fig)


def profil_pantai(folder_gambar, d, x0):
    h, em, ta = d["kedalaman"], d["eta_max"], d["waktu_tiba_s"]
    nx, ny = h.shape
    dx = d["ring"]["dx_m"]
    pantai = sel_pantai(h)
    X = (x0 + (np.arange(nx) + 0.5) * dx) / 1e3
    maks = np.full(nx, np.nan)
    tiba = np.full(nx, np.nan)
    for i in range(nx):
        idx = np.where(pantai[i])[0]
        if len(idx):
            maks[i] = em[i, idx].max()
            tt = ta[i, idx]
            tt = tt[tt >= 0]
            if len(tt):
                tiba[i] = tt.min() / 60.0
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(X, maks, "-", color="#d7301f", lw=1.2)
    ax[0].set_ylabel("Tinggi maksimum di pantai (m)")
    ax[0].grid(alpha=0.3)
    ax[0].set_title(f"Profil sepanjang garis pantai, Mw {d['ring']['Mw']}")
    ax[1].plot(X, tiba, "-", color="#2c7fb8", lw=1.2)
    ax[1].set_ylabel("Waktu tiba pertama (menit)")
    ax[1].set_xlabel("Timur, UTM 49S (km)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(folder_gambar, "profil_pantai.png"), dpi=160)
    plt.close(fig)
    return maks, tiba


def titik_amat(folder_gambar, d, thr):
    A = d["amat"]
    if A is None:
        return []
    nama = [n for n in A.dtype.names if n != "t_s"]
    t = A["t_s"]
    baris = []
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for n in nama:
        e = A[n]
        # definisi sama dengan peta: waktu tiba = pertama kali eta >= ambang (puncak positif)
        k = np.where(e >= thr)[0]
        tiba = t[k[0]] / 60.0 if len(k) else float("nan")
        # gangguan pertama (bisa berupa lembah, karena gelombang awal sering surut dulu)
        k2 = np.where(np.abs(e) >= thr)[0]
        awal = t[k2[0]] / 60.0 if len(k2) else float("nan")
        kmax = int(np.argmax(e))
        baris.append((n, tiba, float(e[kmax]), t[kmax] / 60.0, float(e.min()), awal))
        ax.plot(t / 60.0, e, lw=1.0, label=n)
    ax.set_xlabel("Waktu (menit)")
    ax.set_ylabel("Elevasi muka air (m)")
    ax.set_title("Deret waktu di titik amat")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(folder_gambar, "deret_waktu_titik_amat.png"), dpi=160)
    plt.close(fig)
    with open(os.path.join(folder_gambar, "tabel_titik_amat.csv"), "w", encoding="utf-8") as f:
        f.write("titik,waktu_tiba_menit,tinggi_maks_m,waktu_maks_menit,lembah_min_m,gangguan_pertama_menit\n")
        for b in baris:
            f.write(f"{b[0]},{b[1]:.1f},{b[2]:.2f},{b[3]:.1f},{b[4]:.2f},{b[5]:.1f}\n")
    return baris


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder hasil dari tsunami_fd.py")
    ap.add_argument("--config", help="berkas konfigurasi JSON (untuk menandai titik amat di peta)")
    a = ap.parse_args()

    d = baca(a.folder)
    thr = 0.05
    titik = []
    x0, y0 = d["ring"].get("x0_m", 0.0), d["ring"].get("y0_m", 0.0)
    if a.config:
        with open(a.config, encoding="utf-8") as f:
            cfg = json.load(f)
        thr = cfg.get("run", {}).get("threshold_m", 0.05)
        for g in cfg.get("gauges", []):
            if "xy" in g:
                titik.append((g["name"], g["xy"][0], g["xy"][1]))
            elif "lonlat" in g:
                from tsunami_fd import _lonlat_to_utm
                gx, gy = _lonlat_to_utm(*g["lonlat"])
                titik.append((g["name"], gx, gy))
    d["ring"]["threshold_m"] = thr

    out = os.path.join(a.folder, "gambar")
    os.makedirs(out, exist_ok=True)
    peta(out, d, x0, y0, titik)
    maks, tiba = profil_pantai(out, d, x0)
    baris = titik_amat(out, d, thr)

    h, em, ta = d["kedalaman"], d["eta_max"], d["waktu_tiba_s"]
    laut = h >= HMIN
    pantai = sel_pantai(h)
    with open(os.path.join(out, "ringkasan_luaran.txt"), "w", encoding="utf-8") as f:
        r = d["ring"]
        f.write(f"Skenario Mw {r['Mw']} | L {r['L_km']:.0f} km | W {r['W_km']:.0f} km | slip {r['slip_m']:.2f} m\n")
        f.write(f"Grid {r['nx']} x {r['ny']} | dx {r['dx_m']:.0f} m | dt {r['dt_s']:.2f} s | langkah {r['nsteps']}\n")
        f.write(f"Pengangkatan awal maks {r['eta_awal_maks_m']:.2f} m | penurunan awal min {r['eta_awal_min_m']:.2f} m\n")
        f.write(f"Tinggi maks di seluruh laut: {em[laut].max():.2f} m\n")
        if pantai.any():
            f.write(f"Tinggi maks di sel pantai: {em[pantai].max():.2f} m | rata-rata {em[pantai].mean():.2f} m\n")
            tt = ta[pantai]
            tt = tt[tt >= 0]
            if len(tt):
                f.write(f"Waktu tiba tercepat di pantai: {tt.min()/60:.1f} menit\n")
        f.write("\nTitik amat (titik, tiba menit [eta>=ambang], maks m, waktu maks menit, lembah m, gangguan pertama menit):\n")
        for b in baris:
            f.write(f"  {b[0]}: {b[1]:.1f}  {b[2]:.2f}  {b[3]:.1f}  {b[4]:.2f}  {b[5]:.1f}\n")
    print(open(os.path.join(out, "ringkasan_luaran.txt"), encoding="utf-8").read())
    print("Gambar tersimpan di:", out)


if __name__ == "__main__":
    sys.exit(main())
