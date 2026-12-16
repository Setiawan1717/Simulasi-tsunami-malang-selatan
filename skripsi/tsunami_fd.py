# -*- coding: utf-8 -*-
"""
tsunami_fd.py
=============
Simulasi penjalaran tsunami 2D dengan metode beda hingga eksplisit.

Model   : persamaan air dangkal nonlinear bentuk fluks (eta, M, N) dengan gesekan
          dasar Manning.
Skema   : staggered leap-frog (Goto dkk., 1997): eta di pusat sel, M di tepi sel arah x,
          N di tepi sel arah y; eta pada waktu k*dt, M dan N pada waktu (k+1/2)*dt.
          Adveksi memakai beda upwind, gesekan semi-implisit.
Sumber  : deformasi dasar laut Okada (1985) sebagai kondisi awal eta(x,y,0) = u_z.
Batas   : batas terbuka radiasi Q_n = eta*sqrt(g*h) (Reynolds, 1978) atau dinding;
          garis pantai diperlakukan sebagai dinding vertikal (tanpa inundasi).

Cara pakai (ringkas)
--------------------
    python tsunami_fd.py contoh_config.json      # jalankan simulasi dari berkas konfigurasi
    python verifikasi.py                         # jalankan uji verifikasi
Atau impor sebagai pustaka:  from tsunami_fd import run_simulation, okada_uz, ...

Satuan: SI (meter, detik). Koordinat horizontal: meter (UTM). h = kedalaman positif ke bawah.
Keterbatasan: tidak ada inundasi di darat, tidak ada Coriolis, pasang surut, dan dispersi.
"""
import json
import math
import os
import sys
import time

import numpy as np
from numba import njit, prange

G = 9.81  # percepatan gravitasi (m/s^2)
MU = 3.0e10  # modulus geser (Pa)


# ----------------------------------------------------------------------------
# 1. Parameter sesar dan deformasi Okada
# ----------------------------------------------------------------------------
def moment_from_mw(mw):
    """Momen seismik M0 (N m) dari Mw (Hanks & Kanamori, 1979)."""
    return 10.0 ** (1.5 * mw + 9.1)


def wells_coppersmith_reverse(mw):
    """Panjang L dan lebar W (m) sesar naik dari Mw (Wells & Coppersmith, 1994, tipe reverse).
    log10 L = -2,42 + 0,58 Mw ;  log10 W = -1,61 + 0,41 Mw  (L, W dalam km)."""
    L = 10.0 ** (-2.42 + 0.58 * mw) * 1e3
    W = 10.0 ** (-1.61 + 0.41 * mw) * 1e3
    return L, W


def fault_from_mw(mw, mu=MU):
    """Kembalikan (L, W, slip) dalam meter dari Mw; slip rata-rata D = M0 / (mu L W)."""
    L, W = wells_coppersmith_reverse(mw)
    slip = moment_from_mw(mw) / (mu * L * W)
    return L, W, slip


def okada_uz(E, N, Ec, Nc, depth_c, strike, dip, rake, L, W, slip, mu=MU, nu=0.25):
    """Perpindahan vertikal permukaan u_z (m, positif ke atas) akibat sesar persegi panjang
    di ruang setengah-tak-hingga elastis (Okada, 1985, komponen strike-slip dan dip-slip).

    E, N          : koordinat titik amat (m), larik apa saja bentuknya
    Ec, Nc        : koordinat horizontal PUSAT bidang sesar (m)
    depth_c       : kedalaman pusat bidang sesar (m, positif ke bawah)
    strike, dip, rake : derajat (strike searah jarum jam dari utara; sesar miring ke kanan strike)
    L, W, slip    : panjang sepanjang strike, lebar sepanjang dip, dan slip (m)
    """
    d2r = np.pi / 180.0
    phi, dl, rk = strike * d2r, dip * d2r, rake * d2r
    sd, cd = math.sin(dl), math.cos(dl)
    lam = 2.0 * mu * nu / (1.0 - 2.0 * nu)
    k = mu / (lam + mu)
    dE = np.asarray(E, dtype=float) - Ec
    dN = np.asarray(N, dtype=float) - Nc
    s = dE * math.sin(phi) + dN * math.cos(phi)      # koordinat sepanjang strike
    t = dE * math.cos(phi) - dN * math.sin(phi)      # koordinat horizontal ke arah miring
    x = s + L / 2.0
    y = (W / 2.0) * cd - t                           # horizontal ke arah up-dip dari tepi bawah
    d = depth_c + (W / 2.0) * sd                     # kedalaman tepi bawah sesar
    p = y * cd + d * sd
    q = y * sd - d * cd
    U1, U2 = slip * math.cos(rk), slip * math.sin(rk)

    def f_ss(xi, eta):
        R = np.sqrt(xi ** 2 + eta ** 2 + q ** 2)
        dt_ = eta * sd - q * cd
        I4 = k / cd * (np.log(R + dt_) - sd * np.log(R + eta))
        return dt_ * q / (R * (R + eta)) + q * sd / (R + eta) + I4 * sd

    def f_ds(xi, eta):
        R = np.sqrt(xi ** 2 + eta ** 2 + q ** 2)
        dt_ = eta * sd - q * cd
        X = np.sqrt(xi ** 2 + q ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            I5 = np.where(xi == 0, 0.0,
                          k * 2.0 / cd * np.arctan((eta * (X + q * cd) + X * (R + X) * sd) / (xi * (R + X) * cd)))
            at = np.where(q == 0, 0.0, np.arctan(xi * eta / (q * R)))
        return dt_ * q / (R * (R + xi)) + sd * at - I5 * sd * cd

    def chin(f):  # operator Chinnery ||f||
        return f(x, p) - f(x, p - W) - f(x - L, p) + f(x - L, p - W)

    uz = np.zeros_like(x, dtype=float)
    if abs(U1) > 1e-12:
        uz += -U1 / (2 * np.pi) * chin(f_ss)
    if abs(U2) > 1e-12:
        uz += -U2 / (2 * np.pi) * chin(f_ds)
    return uz


def okada_on_grid(nx, ny, dx, x0, y0, chunk_rows=200, **kw):
    """Hitung u_z di pusat-pusat sel grid (nx, ny); x0, y0 = pojok kiri-bawah domain (m)."""
    xc = x0 + (np.arange(nx) + 0.5) * dx
    out = np.empty((nx, ny))
    yc = y0 + (np.arange(ny) + 0.5) * dx
    for a in range(0, nx, chunk_rows):
        b = min(nx, a + chunk_rows)
        Eg, Ng = np.meshgrid(xc[a:b], yc, indexing="ij")
        out[a:b, :] = okada_uz(Eg, Ng, **kw)
    return out


# ----------------------------------------------------------------------------
# 2. Batimetri
# ----------------------------------------------------------------------------
def synthetic_bathymetry(nx, ny, dx, coast_frac=0.75, h_deep=5000.0, shelf=150.0,
                         shelf_width=40e3, slope_width=80e3):
    """Batimetri sintetis untuk uji/demonstrasi: samudra dalam di selatan (j kecil), lereng,
    paparan landai, lalu daratan di utara. Kembalikan h (m, positif di laut, <= 0 di darat)."""
    y = (np.arange(ny) + 0.5) * dx
    ycoast = coast_frac * ny * dx
    prof = np.empty(ny)
    for j, yy in enumerate(y):
        r = ycoast - yy                                  # jarak dari pantai ke arah laut
        if r <= 0:
            prof[j] = -50.0 - 0.01 * (-r)                # darat
        elif r < shelf_width:
            prof[j] = 5.0 + (shelf - 5.0) * r / shelf_width
        elif r < shelf_width + slope_width:
            frac = (r - shelf_width) / slope_width
            prof[j] = shelf + (h_deep - shelf) * frac
        else:
            prof[j] = h_deep
    return np.tile(prof[None, :], (nx, 1))


def load_bathymetry_geotiff(path, bbox_lonlat, dx, epsg_utm=32749, scale_to_positive_depth=True):
    """Baca raster batimetri (GeoTIFF, mis. BATNAS) dan proyeksikan ke grid UTM beresolusi dx.

    bbox_lonlat = (lon_min, lat_min, lon_max, lat_max). Nilai raster = elevasi (m; laut negatif).
    Kembalikan h (nx, ny) positif di laut, x0, y0 (pojok kiri-bawah, UTM m).
    CATATAN: butuh paket rasterio dan pyproj."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    from pyproj import Transformer

    tr = Transformer.from_crs(4326, epsg_utm, always_xy=True)
    lon0, lat0, lon1, lat1 = bbox_lonlat
    xs, ys = tr.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    nx = int((x1 - x0) // dx)
    ny = int((y1 - y0) // dx)
    dst = np.full((ny, nx), np.nan, dtype="float64")
    transform = from_origin(x0, y0 + ny * dx, dx, dx)
    with rasterio.open(path) as src:
        reproject(source=rasterio.band(src, 1), destination=dst, dst_transform=transform,
                  dst_crs=f"EPSG:{epsg_utm}", dst_nodata=np.nan, resampling=Resampling.bilinear)
    if np.isnan(dst).mean() > 0.02:
        raise ValueError("Lebih dari 2% sel di luar cakupan raster batimetri; periksa bbox/berkas.")
    dst = np.nan_to_num(dst, nan=100.0)                  # sisa kecil dianggap darat
    h = (-dst).T[:, ::-1].copy()                         # (ny,nx) baris-atas-utara -> (nx,ny) j naik ke utara
    return h, x0, y0


# ----------------------------------------------------------------------------
# 3. Kernel numerik (Numba)
# ----------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def k_depth(eta, h, wet, nonlin, Dx, Dy):
    """Kedalaman total D di tepi sel (untuk M dan N). 0 bila salah satu sel tetangga darat."""
    nx, ny = eta.shape
    for ii in prange(nx + 1):
        i = np.int64(ii)
        for j in range(ny):
            if i == 0 or i == nx:
                c = 0 if i == 0 else nx - 1
                if wet[c, j]:
                    Dx[i, j] = h[c, j] + (eta[c, j] if nonlin else 0.0)
                else:
                    Dx[i, j] = 0.0
            else:
                if wet[i - 1, j] and wet[i, j]:
                    Dx[i, j] = 0.5 * (h[i - 1, j] + h[i, j]) + (0.5 * (eta[i - 1, j] + eta[i, j]) if nonlin else 0.0)
                else:
                    Dx[i, j] = 0.0
            if Dx[i, j] < 0.01:
                Dx[i, j] = 0.0
    for ii in prange(nx):
        i = np.int64(ii)
        for j in range(ny + 1):
            if j == 0 or j == ny:
                c = 0 if j == 0 else ny - 1
                if wet[i, c]:
                    Dy[i, j] = h[i, c] + (eta[i, c] if nonlin else 0.0)
                else:
                    Dy[i, j] = 0.0
            else:
                if wet[i, j - 1] and wet[i, j]:
                    Dy[i, j] = 0.5 * (h[i, j - 1] + h[i, j]) + (0.5 * (eta[i, j - 1] + eta[i, j]) if nonlin else 0.0)
                else:
                    Dy[i, j] = 0.0
            if Dy[i, j] < 0.01:
                Dy[i, j] = 0.0


@njit(parallel=True, cache=True)
def k_eta(eta, M, N, wet, dt, dx, dy, t, etamax, tarr, thr):
    """Persamaan kontinuitas; sekaligus catat eta maksimum dan waktu tiba pertama (eta >= thr)."""
    nx, ny = eta.shape
    for ii in prange(nx):
        i = np.int64(ii)
        for j in range(ny):
            if wet[i, j]:
                e = eta[i, j] - dt * ((M[i + 1, j] - M[i, j]) / dx + (N[i, j + 1] - N[i, j]) / dy)
                eta[i, j] = e
                if e > etamax[i, j]:
                    etamax[i, j] = e
                if tarr[i, j] < 0.0 and e >= thr:
                    tarr[i, j] = t


@njit(parallel=True, cache=True)
def k_mom(eta, M, N, Dx, Dy, Mn, Nn, dt, dx, dy, g, nman, nonlin, half):
    """Persamaan momentum arah x dan y pada tepi sel bagian dalam.
    half=True: langkah setengah awal (hanya gradien tekanan, dt sudah dibagi dua oleh pemanggil)."""
    nx, ny = eta.shape
    for ii in prange(1, nx):
        i = np.int64(ii)
        for j in range(ny):
            D = Dx[i, j]
            if D <= 0.0:
                Mn[i, j] = 0.0
                continue
            m = M[i, j]
            grad = g * D * (eta[i, j] - eta[i - 1, j]) / dx
            adv = 0.0
            fr = 0.0
            if not half:
                nb = 0.25 * (N[i - 1, j] + N[i, j] + N[i - 1, j + 1] + N[i, j + 1])
                if nonlin:
                    qa = m * m / D
                    if m >= 0.0:
                        Dm = Dx[i - 1, j]
                        qb = M[i - 1, j] * M[i - 1, j] / Dm if Dm > 0.0 else 0.0
                        ax = (qa - qb) / dx
                    else:
                        Dp = Dx[i + 1, j]
                        qb = M[i + 1, j] * M[i + 1, j] / Dp if Dp > 0.0 else 0.0
                        ax = (qb - qa) / dx
                    v = nb / D
                    if v >= 0.0:
                        jm = j - 1 if j > 0 else j
                        ay = v * (m - M[i, jm]) / dy
                    else:
                        jp = j + 1 if j < ny - 1 else j
                        ay = v * (M[i, jp] - m) / dy
                    adv = ax + ay
                if nman > 0.0:
                    fr = g * nman * nman * math.sqrt(m * m + nb * nb) / D ** (7.0 / 3.0)
            Mn[i, j] = (m - dt * (grad + adv)) / (1.0 + dt * fr)
    for ii in prange(nx):
        i = np.int64(ii)
        for j in range(1, ny):
            D = Dy[i, j]
            if D <= 0.0:
                Nn[i, j] = 0.0
                continue
            n_ = N[i, j]
            grad = g * D * (eta[i, j] - eta[i, j - 1]) / dy
            adv = 0.0
            fr = 0.0
            if not half:
                mb = 0.25 * (M[i, j - 1] + M[i + 1, j - 1] + M[i, j] + M[i + 1, j])
                if nonlin:
                    qa = n_ * n_ / D
                    if n_ >= 0.0:
                        Dm = Dy[i, j - 1]
                        qb = N[i, j - 1] * N[i, j - 1] / Dm if Dm > 0.0 else 0.0
                        ay = (qa - qb) / dy
                    else:
                        Dp = Dy[i, j + 1]
                        qb = N[i, j + 1] * N[i, j + 1] / Dp if Dp > 0.0 else 0.0
                        ay = (qb - qa) / dy
                    u = mb / D
                    if u >= 0.0:
                        im = i - 1 if i > 0 else i
                        ax = u * (n_ - N[im, j]) / dx
                    else:
                        ip = i + 1 if i < nx - 1 else i
                        ax = u * (N[ip, j] - n_) / dx
                    adv = ax + ay
                if nman > 0.0:
                    fr = g * nman * nman * math.sqrt(n_ * n_ + mb * mb) / D ** (7.0 / 3.0)
            Nn[i, j] = (n_ - dt * (grad + adv)) / (1.0 + dt * fr)


def apply_boundaries(eta, h, wet, Mn, Nn, bc, g=G):
    """Syarat batas pada tepi domain. bc = (kiri, kanan, bawah, atas), tiap elemen 'open' atau 'wall'."""
    nx, ny = eta.shape
    c_l = np.sqrt(g * np.maximum(h[0, :], 0.0))
    c_r = np.sqrt(g * np.maximum(h[nx - 1, :], 0.0))
    c_b = np.sqrt(g * np.maximum(h[:, 0], 0.0))
    c_t = np.sqrt(g * np.maximum(h[:, ny - 1], 0.0))
    Mn[0, :] = np.where(wet[0, :] & (bc[0] == "open"), -eta[0, :] * c_l, 0.0)
    Mn[nx, :] = np.where(wet[nx - 1, :] & (bc[1] == "open"), eta[nx - 1, :] * c_r, 0.0)
    Nn[:, 0] = np.where(wet[:, 0] & (bc[2] == "open"), -eta[:, 0] * c_b, 0.0)
    Nn[:, ny] = np.where(wet[:, ny - 1] & (bc[3] == "open"), eta[:, ny - 1] * c_t, 0.0)


def interp_cell(field, x, y, dx, x0=0.0, y0=0.0):
    """Interpolasi bilinear nilai di pusat sel pada titik (x, y)."""
    nx, ny = field.shape
    fx = (x - x0) / dx - 0.5
    fy = (y - y0) / dx - 0.5
    i = int(min(max(math.floor(fx), 0), nx - 2))
    j = int(min(max(math.floor(fy), 0), ny - 2))
    ax = min(max(fx - i, 0.0), 1.0)
    ay = min(max(fy - j, 0.0), 1.0)
    return ((1 - ax) * (1 - ay) * field[i, j] + ax * (1 - ay) * field[i + 1, j]
            + (1 - ax) * ay * field[i, j + 1] + ax * ay * field[i + 1, j + 1])


# ----------------------------------------------------------------------------
# 4. Pengendali simulasi
# ----------------------------------------------------------------------------
def cfl_dt(dx, hmax, courant=0.8, g=G):
    """Langkah waktu dari syarat CFL 2D: dt <= dx / sqrt(2 g hmax); dikalikan bilangan Courant."""
    return courant * dx / math.sqrt(2.0 * g * hmax)


def run_simulation(h, dx, eta0, t_end, x0=0.0, y0=0.0, dt=None, courant=0.8, nonlinear=True,
                   manning=0.025, bc=("open", "open", "open", "open"), gauges=None, thr=0.05,
                   min_depth=1.0, volume_every=50, snapshot_every=None, snapshot_dir=None,
                   progress_every=None, g=G):
    """Jalankan simulasi.

    h        : kedalaman (nx, ny) m, positif di laut; sel dengan h < min_depth dianggap darat (dinding)
    dx       : spasi grid (m), dx = dy
    eta0     : elevasi awal (nx, ny) m
    t_end    : lama simulasi (s)
    gauges   : daftar (nama, x, y) dalam koordinat yang sama dengan x0, y0
    Kembalikan kamus: etamax, tarr (waktu tiba, -1 bila tak tiba), gauges (t, eta), volume, eta (akhir), dt, nsteps.
    """
    h = np.ascontiguousarray(h, dtype=np.float64)
    nx, ny = h.shape
    wet = h >= min_depth
    hmax = float(h[wet].max())
    dt_cfl = cfl_dt(dx, hmax, 1.0, g)
    if dt is None:
        dt = cfl_dt(dx, hmax, courant, g)
    if dt > dt_cfl * (1 + 1e-12):
        raise ValueError(f"dt={dt:.4f} s melanggar syarat CFL (batas {dt_cfl:.4f} s).")
    nsteps = int(round(t_end / dt))
    eta = np.where(wet, eta0, 0.0).astype(np.float64)
    M = np.zeros((nx + 1, ny)); N = np.zeros((nx, ny + 1))
    Mn = np.zeros_like(M); Nn = np.zeros_like(N)
    Dx = np.zeros((nx + 1, ny)); Dy = np.zeros((nx, ny + 1))
    etamax = np.where(wet, eta, 0.0).copy()
    tarr = np.full((nx, ny), -1.0)
    tarr[(eta >= thr) & wet] = 0.0
    nl = bool(nonlinear)

    # langkah setengah awal: M, N pada t = dt/2 (hanya tekanan)
    k_depth(eta, h, wet, nl, Dx, Dy)
    k_mom(eta, M, N, Dx, Dy, Mn, Nn, 0.5 * dt, dx, dx, g, 0.0, nl, True)
    apply_boundaries(eta, h, wet, Mn, Nn, bc, g)
    M, Mn = Mn, M
    N, Nn = Nn, N

    gauges = gauges or []
    gt = [0.0]
    gv = {name: [interp_cell(eta, x, y, dx, x0, y0)] for name, x, y in gauges}
    vol0 = float(eta[wet].sum() * dx * dx)
    vol = [(0.0, vol0)]
    snaps = []
    next_snap = snapshot_every if snapshot_every else None
    if snapshot_dir:
        os.makedirs(snapshot_dir, exist_ok=True)
    t_start = time.time()
    for k in range(1, nsteps + 1):
        t = k * dt
        k_eta(eta, M, N, wet, dt, dx, dx, t, etamax, tarr, thr)
        k_depth(eta, h, wet, nl, Dx, Dy)
        k_mom(eta, M, N, Dx, Dy, Mn, Nn, dt, dx, dx, g, manning, nl, False)
        apply_boundaries(eta, h, wet, Mn, Nn, bc, g)
        M, Mn = Mn, M
        N, Nn = Nn, N
        gt.append(t)
        for name, x, y in gauges:
            gv[name].append(interp_cell(eta, x, y, dx, x0, y0))
        if volume_every and k % volume_every == 0:
            vol.append((t, float(eta[wet].sum() * dx * dx)))
            if not np.isfinite(vol[-1][1]):
                raise FloatingPointError(f"Hasil tidak hingga pada t={t:.1f} s (langkah {k}); periksa dt dan batimetri.")
        if next_snap is not None and t >= next_snap:
            if snapshot_dir:
                np.save(os.path.join(snapshot_dir, f"eta_t{int(round(t)):06d}.npy"), eta.astype(np.float32))
            next_snap += snapshot_every
        if progress_every and k % progress_every == 0:
            el = time.time() - t_start
            print(f"  langkah {k}/{nsteps}  t={t:7.1f} s  eta_maks={etamax.max():.3f} m  ({el:.0f} s berjalan)", flush=True)
    if not np.all(np.isfinite(eta)):
        raise FloatingPointError("Hasil akhir tidak hingga.")
    return dict(etamax=etamax, tarr=tarr, eta=eta, dt=dt, nsteps=nsteps, vol=np.array(vol), vol0=vol0,
                t=np.array(gt), gauges={k_: np.array(v) for k_, v in gv.items()},
                wet=wet, dx=dx, x0=x0, y0=y0, hmax=hmax, runtime=time.time() - t_start)


# ----------------------------------------------------------------------------
# 5. Antarmuka berkas konfigurasi
# ----------------------------------------------------------------------------
def _lonlat_to_utm(lon, lat, epsg=32749):
    from pyproj import Transformer
    return Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)


def run_from_config(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    out = cfg.get("output_dir", "hasil")
    os.makedirs(out, exist_ok=True)
    b = cfg["bathymetry"]
    dx = float(b["dx"])
    if b["type"] == "synthetic":
        nx, ny = int(b["nx"]), int(b["ny"])
        h = synthetic_bathymetry(nx, ny, dx)
        x0, y0 = 0.0, 0.0
    elif b["type"] == "geotiff":
        h, x0, y0 = load_bathymetry_geotiff(b["path"], b["bbox_lonlat"], dx)
        nx, ny = h.shape
    else:
        raise ValueError("bathymetry.type harus 'synthetic' atau 'geotiff'")
    s = cfg["scenario"]
    mw = float(s["Mw"])
    if s.get("L_km") and s.get("W_km") and s.get("slip_m"):
        L, W, slip = s["L_km"] * 1e3, s["W_km"] * 1e3, float(s["slip_m"])
    else:
        L, W, slip = fault_from_mw(mw)
    if "center_lonlat" in s:
        Ec, Nc = _lonlat_to_utm(*s["center_lonlat"])
    else:
        Ec, Nc = s["center_xy"]
    eta0 = okada_on_grid(nx, ny, dx, x0, y0, Ec=Ec, Nc=Nc, depth_c=s["depth_center_km"] * 1e3,
                         strike=s.get("strike", 278.0), dip=s.get("dip", 16.0), rake=s.get("rake", 90.0),
                         L=L, W=W, slip=slip)
    gauges = []
    for gg in cfg.get("gauges", []):
        if "lonlat" in gg:
            gx, gy = _lonlat_to_utm(*gg["lonlat"])
        else:
            gx, gy = gg["xy"]
        gauges.append((gg["name"], gx, gy))
    r = cfg.get("run", {})
    print(f"Grid {nx} x {ny}, dx={dx:.0f} m, Mw={mw}, L={L/1e3:.0f} km, W={W/1e3:.0f} km, slip={slip:.2f} m")
    res = run_simulation(h, dx, eta0, r.get("t_end_s", 10800.0), x0=x0, y0=y0,
                         courant=r.get("courant", 0.8), nonlinear=r.get("nonlinear", True),
                         manning=r.get("manning", 0.025), thr=r.get("threshold_m", 0.05),
                         gauges=gauges, snapshot_every=r.get("snapshot_every_s"),
                         snapshot_dir=os.path.join(out, "snapshot") if r.get("snapshot_every_s") else None,
                         progress_every=r.get("progress_every_steps", 500))
    np.save(os.path.join(out, "eta_max.npy"), res["etamax"])
    np.save(os.path.join(out, "waktu_tiba_s.npy"), res["tarr"])
    np.save(os.path.join(out, "eta_awal.npy"), eta0)
    np.save(os.path.join(out, "kedalaman.npy"), h)
    if gauges:
        arr = np.column_stack([res["t"]] + [res["gauges"][n] for n, _, _ in gauges])
        np.savetxt(os.path.join(out, "titik_amat.csv"), arr, delimiter=",",
                   header="t_s," + ",".join(n for n, _, _ in gauges), comments="")
    with open(os.path.join(out, "ringkasan.json"), "w", encoding="utf-8") as f:
        json.dump({"nx": nx, "ny": ny, "dx_m": dx, "x0_m": float(x0), "y0_m": float(y0), "dt_s": res["dt"], "nsteps": res["nsteps"],
                   "Mw": mw, "L_km": L / 1e3, "W_km": W / 1e3, "slip_m": slip,
                   "eta_max_m": float(res["etamax"].max()), "eta_awal_maks_m": float(eta0.max()),
                   "eta_awal_min_m": float(eta0.min()), "waktu_komputasi_s": res["runtime"]}, f, indent=2)
    print(f"Selesai dalam {res['runtime']:.0f} s. eta maksimum = {res['etamax'].max():.2f} m. Hasil di: {out}/")
    return res


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    run_from_config(sys.argv[1])
