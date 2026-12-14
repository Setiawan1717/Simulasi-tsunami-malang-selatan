"""Tsunami Malang Selatan dengan batimetri asli (ETOPO 2022, NOAA).

Persamaan dan skema sama dengan simulasi_tsunami.py, ditambah topeng darat:
muka sel yang berbatasan dengan darat tidak dilalui fluks (dinding pantul).
Sumber gempa: sesar naik pada bidang kontak subduksi, dihitung dengan model Okada (1985).
Ukuran sesar dari skala Strasser dkk. (2010); parameter geometri adalah asumsi skenario.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from okada import uz_dipslip
from simulasi_tsunami import langkah_awal, langkah

g = 9.81
AKAR = os.path.dirname(os.path.abspath(__file__))
LAT0, LAT1, LON0, LON1 = -10.8, -7.92, 111.82, 113.59
KM_LAT = 110.6
KM_LON = 111.32 * np.cos(np.radians(-9.0))
H_MIN = 10.0            # kedalaman minimum sel laut (m)
AMBANG = 0.05           # |eta| penanda gelombang tiba (m)
LOKASI = {"Ngliyep": (-8.385, 112.424), "Balekambang": (-8.403, 112.534),
          "Sendang Biru": (-8.434, 112.684)}
STASIUN_LINTANG = -8.55  # stasiun pantau lepas pantai di selatan tiap lokasi
SKENARIO = {"Mw 7,8": 7.8, "Mw 8,2": 8.2, "Mw 8,7": 8.7}
UTAMA = "Mw 8,2"
# geometri bidang sesar (asumsi): tepi atas dekat palung, miring ke utara
BUJUR_SESAR, LINTANG_ATAS = 112.60, -10.30
JURUS, KEMIRINGAN, DALAM_ATAS = 280.0, 12.0, 7.0    # derajat, derajat, km
MU = 30e9                                           # modulus geser (Pa)


def muat(dx=1000.0):
    d = np.load(os.path.join(AKAR, "data", "batimetri.npz"))
    lat, lon, z = d["lat"], d["lon"], d["z"].astype(float)
    nx = int((LON1 - LON0) * KM_LON * 1000 / dx)
    ny = int((LAT1 - LAT0) * KM_LAT * 1000 / dx)
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    bujur = LON0 + x / 1000 / KM_LON
    lintang = LAT0 + y / 1000 / KM_LAT
    tmp = np.array([np.interp(bujur, lon, baris) for baris in z])
    zz = np.array([np.interp(lintang, lat, kolom) for kolom in tmp.T]).T
    laut = zz < 0
    h = np.where(laut, np.maximum(-zz, H_MIN), 0.0)
    return dict(x=x, y=y, lon=bujur, lat=lintang, z=zz, h=h, laut=laut, dx=dx)


def muka(h, laut):
    """Kedalaman di muka sel; nol jika salah satu sisinya darat atau tepi domain."""
    hx = np.where(laut[:, 1:] & laut[:, :-1], 0.5 * (h[:, 1:] + h[:, :-1]), 0.0)
    hy = np.where(laut[1:, :] & laut[:-1, :], 0.5 * (h[1:, :] + h[:-1, :]), 0.0)
    return hx, hy


def hitung_F(eta, hx, hy):
    F = np.zeros_like(eta)
    qx = hx * (eta[:, 1:] - eta[:, :-1])
    qy = hy * (eta[1:, :] - eta[:-1, :])
    F[:, :-1] += qx
    F[:, 1:] -= qx
    F[:-1, :] += qy
    F[1:, :] -= qy
    return F


def sesar(mw):
    """Panjang dan lebar (km) dari Strasser dkk. (2010); slip (m) dari momen seismik."""
    L = 10**(-2.477 + 0.585 * mw)
    W = 10**(-0.882 + 0.351 * mw)
    slip = 10**(1.5 * mw + 9.1) / (MU * L * 1000 * W * 1000)
    return L, W, slip


def sumber(m, mw):
    """Elevasi awal muka air = perpindahan vertikal dasar laut menurut Okada."""
    L, W, slip = sesar(mw)
    BUJ, LIN = np.meshgrid(m["lon"], m["lat"])
    timur = (BUJ - BUJUR_SESAR) * KM_LON
    utara = (LIN - LINTANG_ATAS) * KM_LAT
    phi = np.radians(JURUS)
    sd, cd = np.sin(np.radians(KEMIRINGAN)), np.cos(np.radians(KEMIRINGAN))
    x = timur * np.sin(phi) + utara * np.cos(phi) + L / 2
    y = -timur * np.cos(phi) + utara * np.sin(phi) + W * cd   # asal di tepi bawah
    return uz_dipslip(x, y, DALAM_ATAS + W * sd, KEMIRINGAN, L, W, slip) * m["laut"]


def redaman(m, lebar=20e3, a=0.015, dt=2.0):
    X, Y = np.meshgrid(m["x"], m["y"])
    jarak = np.minimum.reduce([X, m["x"][-1] - X, Y])
    sisa = np.clip(lebar - jarak, 0, None) / 1000.0
    return np.exp(-(a * sisa)**2 * (dt / 2.0))


def baca(m, medan, lintang, bujur):
    """Interpolasi bilinear pada koordinat tetap (sama untuk semua resolusi grid)."""
    i = np.interp(bujur, m["lon"], np.arange(len(m["lon"])))
    j = np.interp(lintang, m["lat"], np.arange(len(m["lat"])))
    i0, j0 = int(i), int(j)
    fx, fy = i - i0, j - j0
    kotak = medan[j0:j0 + 2, i0:i0 + 2]
    return np.array([1 - fy, fy]) @ kotak @ np.array([1 - fx, fx])


def simulasi(m, eta0, dt=2.0, t_akhir=3600.0, simpan_tiap=60.0):
    C = np.sqrt(g * m["h"].max()) * dt / m["dx"]
    assert C <= 1 / np.sqrt(2), f"Tidak stabil: C = {C:.3f}"
    k = g * dt**2 / m["dx"]**2
    hx, hy = muka(m["h"], m["laut"])
    peredam = redaman(m, dt=dt)
    bujur_st = [lo for _, lo in LOKASI.values()]
    st = lambda f: [baca(m, f, STASIUN_LINTANG, lo) for lo in bujur_st]

    lama = eta0.copy()
    eta = langkah_awal(lama, hitung_F(lama, hx, hy), k)
    n_akhir = int(round(t_akhir / dt))
    tiap = int(round(simpan_tiap / dt))
    maks = np.maximum(lama, eta)
    tiba = np.full(eta.shape, np.nan)
    rekam = np.zeros((n_akhir + 1, len(bujur_st)))
    rekam[0] = st(lama)
    rekam[1] = st(eta)
    cuplikan = {0.0: lama.copy()}
    for n in range(1, n_akhir):
        baru = langkah(eta, lama, hitung_F(eta, hx, hy), k)
        lama, eta = eta * peredam, baru * peredam
        np.maximum(maks, eta, out=maks)
        tiba[np.isnan(tiba) & (np.abs(eta - eta0) > AMBANG)] = (n + 1) * dt / 60
        rekam[n + 1] = st(eta)
        if (n + 1) % tiap == 0:
            cuplikan[(n + 1) * dt] = eta.copy()
    return dict(eta=eta, maks=maks, tiba=tiba, rekam=rekam, cuplikan=cuplikan,
                waktu=np.arange(n_akhir + 1) * dt, C=C)


def pesisir(m, r):
    """Sel laut yang bersentuhan dengan pantai selatan, satu per kolom bujur."""
    buj, maks, tiba = [], [], []
    for i in range(len(m["lon"])):
        darat = np.where(~m["laut"][:, i] & (m["lat"] > -8.6))[0]
        if len(darat) == 0 or darat[0] == 0 or not 112.2 <= m["lon"][i] <= 113.1:
            continue
        j = darat[0] - 1
        buj.append(m["lon"][i]); maks.append(r["maks"][j, i]); tiba.append(r["tiba"][j, i])
    return np.array(buj), np.array(maks), np.array(tiba)


# ---------------------------------------------------------------- grafik
def peta(ax, m, data, judul, cmap, vmin, vmax):
    luas = [m["lon"][0], m["lon"][-1], m["lat"][0], m["lat"][-1]]
    im = ax.imshow(np.where(m["laut"], data, np.nan), origin="lower", extent=luas,
                   cmap=cmap, vmin=vmin, vmax=vmax, aspect=KM_LAT / KM_LON)
    ax.imshow(np.where(m["laut"], np.nan, m["z"]), origin="lower", extent=luas,
              cmap="YlGn_r", vmin=0, vmax=3000, aspect=KM_LAT / KM_LON)
    ax.contour(m["lon"], m["lat"], m["z"], [0], colors="k", linewidths=0.8)
    for nama, (la, lo) in LOKASI.items():
        ax.plot(lo, la, "k.", ms=5)
    ax.set_title(judul); ax.set_xlabel("bujur (°BT)"); ax.set_ylabel("lintang (°)")
    return im


def buat_grafik(m, r, semua, keluar):
    p = lambda nama: os.path.join(keluar, nama)

    fig, ax = plt.subplots(figsize=(7, 8), constrained_layout=True)
    im = peta(ax, m, -m["z"], "Batimetri (ETOPO 2022)", "Blues", 0, 6500)
    ax.contour(m["lon"], m["lat"], m["z"], [-4000, -2000, -1000, -200], colors="gray", linewidths=0.5)
    for nama, (la, lo) in LOKASI.items():
        ax.annotate(nama, (lo, la), fontsize=7, rotation=45, xytext=(0, 6), textcoords="offset points")
    fig.colorbar(im, ax=ax, label="kedalaman (m)", shrink=0.8)
    fig.savefig(p("batimetri.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(13, 11), constrained_layout=True)
    for ax, menit in zip(axs.flat, (0, 8, 16, 24, 32, 45)):
        im = peta(ax, m, r["cuplikan"][menit * 60.0], f"t = {menit} menit", "RdBu_r", -2, 2)
    fig.colorbar(im, ax=axs, label="elevasi (m)", shrink=0.6)
    fig.savefig(p("cuplikan.png"), dpi=130); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 8), constrained_layout=True)
    im = peta(axs[0], m, r["maks"], "Elevasi maksimum", "turbo", 0, 8)
    fig.colorbar(im, ax=axs[0], label="m", shrink=0.7, extend="max")
    im = peta(axs[1], m, r["tiba"], "Waktu tiba", "viridis_r", 0, 60)
    axs[1].contour(m["lon"], m["lat"], np.where(m["laut"], r["tiba"], np.nan),
                   range(5, 60, 5), colors="k", linewidths=0.4)
    fig.colorbar(im, ax=axs[1], label="menit", shrink=0.7)
    fig.savefig(p("maksimum_dan_waktu_tiba.png"), dpi=130); plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for nama, rr in semua.items():
        buj, maks, tiba = pesisir(m, rr)
        axs[0].plot(buj, maks, label=nama); axs[1].plot(buj, tiba, label=nama)
    for ax in axs:
        for nama, (_, lo) in LOKASI.items():
            ax.axvline(lo, color="gray", lw=0.5, ls=":")
    axs[0].set_ylabel("elevasi maks (m)"); axs[0].legend()
    axs[1].set_ylabel("waktu tiba (menit)"); axs[1].set_xlabel("bujur (°BT)")
    fig.savefig(p("pesisir.png"), dpi=150); plt.close(fig)

    plt.figure(figsize=(10, 4))
    for nama, seri in zip(LOKASI, r["rekam"].T):
        plt.plot(r["waktu"] / 60, seri, label=f"lepas pantai {nama}")
    plt.xlabel("waktu (menit)"); plt.ylabel("eta (m)"); plt.legend(); plt.tight_layout()
    plt.savefig(p("stasiun.png"), dpi=150); plt.close()

    s = 2
    BUJ, LIN = np.meshgrid(m["lon"][::s], m["lat"][::s])
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(projection="3d")
    air = np.where(m["laut"], r["cuplikan"][16 * 60.0], np.nan)[::s, ::s]
    ax.plot_surface(BUJ, LIN, air, cmap="RdBu_r", vmin=-2, vmax=2, rcount=150, ccount=110)
    ax.set_zlim(-4, 5); ax.view_init(35, -60); ax.set_title("Muka air pada t = 16 menit")
    ax.set_xlabel("bujur"); ax.set_ylabel("lintang"); ax.set_zlabel("eta (m)")
    fig.savefig(p("muka_air_3d.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 7), constrained_layout=True)
    waktu = sorted(r["cuplikan"])
    im = peta(ax, m, r["cuplikan"][0.0], "", "RdBu_r", -2, 2)
    fig.colorbar(im, ax=ax, label="elevasi (m)", shrink=0.8)

    def perbarui(t):
        im.set_data(np.where(m["laut"], r["cuplikan"][t], np.nan))
        ax.set_title(f"t = {t / 60:.0f} menit")
        return [im]

    FuncAnimation(fig, perbarui, frames=waktu).save(p("tsunami.gif"), writer=PillowWriter(fps=8), dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- pemeriksaan
def tes():
    m = muat(2000.0)
    hx, hy = muka(m["h"], m["laut"])
    acak = np.random.default_rng(0).random(m["h"].shape)
    F = hitung_F(acak, hx, hy)
    for nama, ok in [("air tenang tetap tenang", np.allclose(hitung_F(np.ones_like(acak), hx, hy), 0)),
                     ("volume kekal", abs(F.sum()) < 1e-6 * np.abs(F).sum()),
                     ("tidak ada fluks ke darat", np.allclose(F[~m["laut"]], 0))]:
        print(("LULUS  " if ok else "GAGAL  ") + nama)
        assert ok


def konvergensi():
    hasil = {}
    for dx, dt in [(2000, 4), (1000, 2), (500, 1), (250, 0.5)]:
        m = muat(dx)
        r = simulasi(m, sumber(m, SKENARIO[UTAMA]), dt=dt, t_akhir=1800, simpan_tiap=1800)
        hasil[dx] = r["rekam"][::int(round(4 / dt))]      # sampel tiap 4 detik
    ref = hasil[250]
    print("\nKonvergensi grid di stasiun lepas pantai (30 menit, acuan dx = 250 m)")
    for dx in (2000, 1000, 500):
        for i, nama in enumerate(LOKASI):
            galat = np.linalg.norm(hasil[dx][:, i] - ref[:, i]) / np.linalg.norm(ref[:, i])
            puncak = abs(hasil[dx][:, i].max() / ref[:, i].max() - 1)
            print(f"  dx = {dx:4d} m  {nama:13s} galat gelombang = {galat:.3f}  "
                  f"galat puncak = {puncak:.3f}")


def utama(keluar="."):
    tes()
    konvergensi()
    m = muat()
    semua = {n: simulasi(m, sumber(m, p)) for n, p in SKENARIO.items()}
    print(f"\nGrid {len(m['x'])} x {len(m['y'])}, h maks {m['h'].max():.0f} m, "
          f"C = {semua[UTAMA]['C']:.3f}")
    for nama, r in semua.items():
        print(f"\nSkenario {nama}")
        for i, lok in enumerate(LOKASI):
            seri = r["rekam"][:, i]
            tiba = np.argmax(np.abs(seri - seri[0]) > AMBANG)
            h_st = baca(m, m["h"], STASIUN_LINTANG, LOKASI[lok][1])
            print(f"  {lok:13s} h = {h_st:4.0f} m | tiba {r['waktu'][tiba] / 60:5.1f} mnt | "
                  f"maks {seri.max():5.2f} m pada {r['waktu'][seri.argmax()] / 60:5.1f} mnt | "
                  f"min {seri.min():5.2f} m")
        buj, maks, tiba = pesisir(m, r)
        print(f"  pesisir: maks {maks.max():.2f} m di {buj[maks.argmax()]:.2f} BT, "
              f"rata-rata {maks.mean():.2f} m, tiba tercepat {np.nanmin(tiba):.1f} mnt")
    buat_grafik(m, semua[UTAMA], semua, keluar)


if __name__ == "__main__":
    utama()
