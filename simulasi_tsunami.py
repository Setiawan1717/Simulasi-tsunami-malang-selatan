"""Simulasi tsunami Malang Selatan: persamaan air dangkal linear 2D (beda hingga eksplisit).

  d2(eta)/dt2 = div( g h grad(eta) )

Indeks array: eta[j, i], j = arah selatan -> utara, i = arah barat -> timur.
Cara pakai: jalankan file ini.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

g = 9.81                      # m/s^2
LX, LY = 200e3, 150e3         # ukuran domain (m)


# ====================== INTI FDM  ======================
def hitung_F(eta, h):
    """Kembalikan F (bentuk sama dengan eta):
    F = h(i+1/2)(eta[i+1]-eta[i]) - h(i-1/2)(eta[i]-eta[i-1]) + suku serupa arah j.
    h(i+1/2) = rata-rata h dua sel bertetangga. Tepi domain: Neumann.
    """
    # bingkai satu sel bernilai sama dengan tepi -> fluks di batas nol (Neumann)
    e = np.pad(eta, 1, mode="edge")
    H = np.pad(h, 1, mode="edge")
    ec, hc = e[1:-1, 1:-1], H[1:-1, 1:-1]

    # fluks di muka sel: h rata-rata dua sel x selisih eta
    timur   = 0.5 * (hc + H[1:-1, 2:])  * (e[1:-1, 2:] - ec)
    barat   = 0.5 * (hc + H[1:-1, :-2]) * (ec - e[1:-1, :-2])
    utara   = 0.5 * (hc + H[2:, 1:-1])  * (e[2:, 1:-1] - ec)
    selatan = 0.5 * (hc + H[:-2, 1:-1]) * (ec - e[:-2, 1:-1])

    return (timur - barat) + (utara - selatan)


def langkah_awal(eta0, F0, k):
    """Kembalikan eta pada n=1 (kecepatan awal nol). k = g*dt^2/dx^2."""
    return eta0 + 0.5 * k * F0


def langkah(eta, eta_lama, F, k):
    """Kembalikan eta pada n+1. k = g*dt^2/dx^2."""
    return 2 * eta - eta_lama + k * F


# ============================ TES OTOMATIS ============================
def tes_inti():
    ny, nx = 6, 8
    J, I = np.mgrid[0:ny, 0:nx].astype(float)
    h0 = np.full((ny, nx), 5.0)
    d = (slice(1, -1), slice(1, -1))      # titik bagian dalam

    def cek(nama, ok):
        print(("LULUS  " if ok else "GAGAL  ") + nama)
        if not ok:
            raise SystemExit("Perbaiki dulu fungsi di atas.")

    cek("bentuk keluaran", hitung_F(I, h0).shape == (ny, nx))
    cek("muka air rata -> F = 0", np.allclose(hitung_F(np.ones((ny, nx)), h0), 0))
    cek("turunan kedua arah x", np.allclose(hitung_F(I**2, h0)[d], 10))
    cek("turunan kedua arah y", np.allclose(hitung_F(J**2, h0)[d], 10))
    cek("kedalaman bervariasi arah x", np.allclose(hitung_F(I, I + 1)[d], 1))
    cek("kedalaman bervariasi arah y", np.allclose(hitung_F(J, J + 1)[d], 1))
    rng = np.random.default_rng(0)
    a, b = rng.random((ny, nx)), 1 + rng.random((ny, nx))
    cek("tepi Neumann (volume kekal)", abs(hitung_F(a, b).sum()) < 1e-9)
    cek("langkah awal", np.allclose(langkah_awal(a, b, 0.2), a + 0.1 * b))
    cek("langkah waktu", np.allclose(langkah(a, b, I, 0.2), 2 * a - b + 0.2 * I))


# ============================ PERSIAPAN ============================
def grid(dx):
    x = (np.arange(int(round(LX / dx))) + 0.5) * dx
    y = (np.arange(int(round(LY / dx))) + 0.5) * dx
    return x, y


def kedalaman(x, y, h_lepas=4000.0, h_pantai=20.0):
    _, Y = np.meshgrid(x, y)
    return h_lepas - (h_lepas - h_pantai) * Y / LY


def sumber(x, y, A=2.0, x0=100e3, y0=50e3, sigma=20e3):
    X, Y = np.meshgrid(x, y)
    return A * np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2))


def redaman(x, y, dx, lebar=20e3, a=0.015, dx_acuan=1000.0, dt=2.0, dt_acuan=2.0):
    """Sponge di selatan, barat, timur. Pantai (utara) tetap memantul."""
    X, Y = np.meshgrid(x, y)
    jarak = np.minimum.reduce([X, LX - X, Y])          # jarak ke tepi laut (m)
    sisa = np.clip(lebar - jarak, 0, None) / dx_acuan
    return np.exp(-(a * sisa)**2 * (dt / dt_acuan))


# ============================ PENYELESAI ============================
def simulasi(dx=1000.0, dt=2.0, t_akhir=1800.0, h_lepas=4000.0, simpan_tiap=60.0,
             stasiun_km=(60, 30, 5)):
    x, y = grid(dx)
    h = kedalaman(x, y, h_lepas)
    C = np.sqrt(g * h.max()) * dt / dx
    assert C <= 1 / np.sqrt(2), f"Tidak stabil: C = {C:.3f}"
    k = g * dt**2 / dx**2
    peredam = redaman(x, y, dx, dt=dt)

    eta_lama = sumber(x, y)
    eta = langkah_awal(eta_lama, hitung_F(eta_lama, h), k)

    n_akhir = int(round(t_akhir / dt))
    tiap = int(round(simpan_tiap / dt))
    i_st = np.argmin(abs(x - 100e3))
    j_st = [np.argmin(abs(y - (LY - s * 1000))) for s in stasiun_km]
    waktu = np.arange(n_akhir + 1) * dt
    rekam = np.zeros((n_akhir + 1, len(j_st)))
    rekam[0], rekam[1] = eta_lama[j_st, i_st], eta[j_st, i_st]
    maks = np.maximum(eta_lama, eta)
    cuplikan = {0.0: eta_lama.copy()}

    for n in range(1, n_akhir):
        baru = langkah(eta, eta_lama, hitung_F(eta, h), k)
        eta_lama, eta = eta * peredam, baru * peredam
        maks = np.maximum(maks, eta)
        rekam[n + 1] = eta[j_st, i_st]
        if (n + 1) % tiap == 0:
            cuplikan[(n + 1) * dt] = eta.copy()

    return dict(x=x, y=y, h=h, eta=eta, maks=maks, waktu=waktu, rekam=rekam,
                cuplikan=cuplikan, h_st=h[j_st, i_st], stasiun_km=stasiun_km, C=C)


# ============================ VALIDASI ============================
def validasi_analitik(h0=1000.0, dx=1000.0, dt=4.0, t=200.0):
    """Pulsa bidang pada kedalaman seragam dibandingkan solusi d'Alembert."""
    x = (np.arange(10) + 0.5) * dx
    y = (np.arange(300) + 0.5) * dx
    Y = np.meshgrid(x, y)[1]
    f = lambda s: np.exp(-(s - 150e3)**2 / (2 * 10e3**2))
    h = np.full(Y.shape, h0)
    k = g * dt**2 / dx**2
    lama = f(Y)
    eta = langkah_awal(lama, hitung_F(lama, h), k)
    for _ in range(1, int(round(t / dt))):
        lama, eta = eta, langkah(eta, lama, hitung_F(eta, h), k)
    c = np.sqrt(g * h0)
    eks = 0.5 * (f(Y - c * t) + f(Y + c * t))
    galat = np.linalg.norm(eta - eks) / np.linalg.norm(eks)
    print(f"\nGalat L2 relatif (d'Alembert): {galat:.3e}")
    plt.figure(figsize=(8, 4))
    plt.plot(y / 1e3, eks[:, 0], label="analitik")
    plt.plot(y / 1e3, eta[:, 0], "--", label="numerik")
    plt.xlabel("y (km)"); plt.ylabel("eta (m)"); plt.legend(); plt.tight_layout()
    plt.savefig("validasi.png", dpi=150); plt.close()


def konvergensi():
    hasil = {}
    for dx, dt in [(2000, 4), (1000, 2), (500, 1)]:
        hasil[dx] = simulasi(dx=dx, dt=dt, t_akhir=600, simpan_tiap=600)
    acuan = hasil[500]
    print("\nKonvergensi grid pada t = 600 s (acuan dx = 500 m)")
    for dx in (2000, 1000):
        r = hasil[dx]
        # interpolasi acuan ke titik grid kasar
        tmp = np.array([np.interp(r["x"], acuan["x"], baris) for baris in acuan["eta"]])
        ref = np.array([np.interp(r["y"], acuan["y"], kolom) for kolom in tmp.T]).T
        print(f"  dx = {dx} m : galat = {np.linalg.norm(r['eta'] - ref) / np.linalg.norm(ref):.3e}")


# ============================ GRAFIK ============================
def gambar_medan(ax, r, data, judul, cmap="RdBu_r", vmin=-1.0, vmax=1.0):
    im = ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=[0, LX / 1e3, 0, LY / 1e3])
    ax.set_title(judul); ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
    return im


def buat_grafik(r):
    fig, axs = plt.subplots(3, 2, figsize=(10, 11), constrained_layout=True)
    for ax in axs.flat:
        ax.axis("off")
    for ax, menit in zip(axs.flat, (0, 5, 10, 15, 20)):
        ax.axis("on")
        im = gambar_medan(ax, r, r["cuplikan"][menit * 60.0], f"t = {menit} menit")
    fig.colorbar(im, ax=axs, label="elevasi (m)", shrink=0.6)
    fig.savefig("cuplikan.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    im = gambar_medan(ax, r, r["maks"], "Elevasi maksimum", "viridis", 0, r["maks"].max())
    fig.colorbar(im, ax=ax, label="m")
    fig.savefig("maksimum.png", dpi=150); plt.close(fig)

    plt.figure(figsize=(9, 4))
    for s, seri in zip(r["stasiun_km"], r["rekam"].T):
        plt.plot(r["waktu"] / 60, seri, label=f"{s} km dari pantai")
    plt.xlabel("waktu (menit)"); plt.ylabel("eta (m)"); plt.legend(); plt.tight_layout()
    plt.savefig("stasiun.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    waktu = sorted(r["cuplikan"])
    im = gambar_medan(ax, r, r["cuplikan"][waktu[0]], "")
    fig.colorbar(im, ax=ax, label="elevasi (m)")

    def perbarui(t):
        im.set_data(r["cuplikan"][t]); ax.set_title(f"t = {t / 60:.1f} menit")
        return [im]

    FuncAnimation(fig, perbarui, frames=waktu).save("tsunami.gif", writer=PillowWriter(fps=8))
    plt.close(fig)


def ringkas(r, label):
    print(f"\n{label} (C = {r['C']:.3f})")
    print("  stasiun | kedalaman | waktu puncak | elevasi maks")
    for s, hs, seri in zip(r["stasiun_km"], r["h_st"], r["rekam"].T):
        n = np.argmax(seri)
        print(f"  {s:4d} km | {hs:7.0f} m | {r['waktu'][n] / 60:8.1f} mnt | {seri[n]:6.2f} m")


if __name__ == "__main__":
    tes_inti()
    validasi_analitik()
    konvergensi()
    utama = simulasi(simpan_tiap=30)
    ringkas(utama, "Kasus utama: laut lepas 4000 m")
    ringkas(simulasi(h_lepas=2000), "Sensitivitas: laut lepas 2000 m")
    buat_grafik(utama)
    print("\nSelesai: validasi.png, cuplikan.png, maksimum.png, stasiun.png, tsunami.gif")
