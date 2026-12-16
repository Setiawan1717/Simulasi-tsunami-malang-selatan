"""
Luaran 4: uji konvergensi grid dan validasi K, kappa (Aida, 1978).

1) Konvergensi grid: jalankan satu skenario pada tiga resolusi (rasio 2) lalu hitung
   selisih RMS medan eta_max, orde pengamatan p (Richardson) dan GCI (Roache) di titik amat.

   python konvergensi.py grid konfigurasi.json --dx 740 370 185
   python konvergensi.py grid contoh_config.json --dx 4000 2000 1000      # contoh DEMO sintetis
   python konvergensi.py grid konfigurasi.json --dx 740 370 185 --analisis-saja   # bila sudah dijalankan

   Untuk batimetri sintetis, jumlah sel (nx, ny) diskalakan agar luas domain tetap.
   Untuk batimetri geotiff, cukup dx yang diganti (domain ditentukan bbox_lonlat).
   Kecil-ke-besar: argumen --dx berurutan dari KASAR ke HALUS.

2) K dan kappa: bandingkan tinggi hasil simulasi dengan data pengamatan (mis. run-up survei
   atau marigram) pada titik-titik tertentu.

   python konvergensi.py kk hasil_folder pengamatan.csv

   pengamatan.csv berisi kolom:  nama,x_m,y_m,tinggi_obs_m     (koordinat UTM, meter)
                          atau:  nama,lon,lat,tinggi_obs_m
   Rumus (Aida, 1978):  Ki = obs_i / sim_i,
       log K = (1/n) sum log Ki,   log kappa = sqrt( (1/n) sum (log Ki)^2 - (log K)^2 )
   Kriteria yang dipakai di proposal: 0,8 < K < 1,2 dan kappa < 1,45.
"""
import argparse
import csv
import copy
import json
import math
import os
import sys

import numpy as np


# ---------------------------------------------------------------- K dan kappa
def kappa_aida(obs, sim):
    obs = np.asarray(obs, float)
    sim = np.asarray(sim, float)
    ok = (obs > 0) & (sim > 0)
    if ok.sum() < 1:
        raise ValueError("tidak ada pasangan data positif")
    lk = np.log(obs[ok] / sim[ok])
    logK = lk.mean()
    logkap = math.sqrt(max((lk ** 2).mean() - logK ** 2, 0.0))
    return math.exp(logK), math.exp(logkap), int(ok.sum())


def cmd_kk(folder, csv_path):
    from tsunami_fd import interp_cell, _lonlat_to_utm
    em = np.load(os.path.join(folder, "eta_max.npy"))
    with open(os.path.join(folder, "ringkasan.json"), encoding="utf-8") as f:
        r = json.load(f)
    dx, x0, y0 = r["dx_m"], r.get("x0_m", 0.0), r.get("y0_m", 0.0)
    nama, obs, sim = [], [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if "x_m" in row and row["x_m"] != "":
                x, y = float(row["x_m"]), float(row["y_m"])
            else:
                x, y = _lonlat_to_utm(float(row["lon"]), float(row["lat"]))
            nama.append(row["nama"])
            obs.append(float(row["tinggi_obs_m"]))
            sim.append(float(interp_cell(em, x, y, dx, x0, y0)))
    K, kap, n = kappa_aida(obs, sim)
    lulus = (0.8 < K < 1.2) and (kap < 1.45)
    out = os.path.join(folder, "gambar")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tabel_K_kappa.csv"), "w", encoding="utf-8") as f:
        f.write("nama,tinggi_obs_m,tinggi_sim_m,rasio_obs_per_sim\n")
        for a, b, c in zip(nama, obs, sim):
            f.write(f"{a},{b:.2f},{c:.2f},{(b / c if c > 0 else float('nan')):.3f}\n")
        f.write(f"\nK,{K:.3f}\nkappa,{kap:.3f}\nn,{n}\n")
    print(f"n = {n} titik | K = {K:.3f} | kappa = {kap:.3f} | kriteria 0,8<K<1,2 dan kappa<1,45: "
          f"{'TERPENUHI' if lulus else 'TIDAK terpenuhi'}")
    print("Tabel:", os.path.join(out, "tabel_K_kappa.csv"))
    return K, kap


# ---------------------------------------------------------------- konvergensi grid
def blok_rata(a, r):
    nx, ny = a.shape
    nx2, ny2 = nx // r * r, ny // r * r
    return a[:nx2, :ny2].reshape(nx2 // r, r, ny2 // r, r).mean(axis=(1, 3))


def blok_basah(h, r, hmin=1.0):
    nx, ny = h.shape
    nx2, ny2 = nx // r * r, ny // r * r
    w = (h[:nx2, :ny2] >= hmin).reshape(nx2 // r, r, ny2 // r, r)
    return w.all(axis=(1, 3))


def rms_selisih(a_kasar, a_halus, h_kasar, h_halus, r=2):
    """RMS selisih eta_max: medan halus dirata-ratakan per blok r x r ke grid kasar (sel basah di kedua grid)."""
    ah = blok_rata(a_halus, r)
    wet = blok_basah(h_halus, r) & (h_kasar[: ah.shape[0], : ah.shape[1]] >= 1.0)
    ak = a_kasar[: ah.shape[0], : ah.shape[1]]
    d = (ak - ah)[wet]
    return float(np.sqrt(np.mean(d ** 2))), float(np.max(np.abs(d))), int(wet.sum())


def richardson(f1, f2, f3, r=2.0):
    """f1 kasar, f2 sedang, f3 halus. Kembalikan (p, GCI_halus_persen) atau (None, None) bila tak monoton."""
    e21 = f2 - f1
    e32 = f3 - f2
    if e21 == 0 or e32 == 0 or e21 * e32 < 0:
        return None, None
    p = math.log(abs(e21 / e32)) / math.log(r)
    eps = abs((f3 - f2) / f3) if f3 != 0 else float("nan")
    gci = 1.25 * eps / (r ** p - 1.0) * 100.0
    return p, gci


def baca_hasil(folder):
    d = {"em": np.load(os.path.join(folder, "eta_max.npy")),
         "h": np.load(os.path.join(folder, "kedalaman.npy"))}
    with open(os.path.join(folder, "ringkasan.json"), encoding="utf-8") as f:
        d["ring"] = json.load(f)
    p = os.path.join(folder, "titik_amat.csv")
    d["amat"] = np.genfromtxt(p, delimiter=",", names=True) if os.path.exists(p) else None
    return d


def jalankan_tiga(cfg_path, dxs, prefix):
    from tsunami_fd import run_from_config
    with open(cfg_path, encoding="utf-8") as f:
        base = json.load(f)
    folders = []
    nx0 = ny0 = dx0 = None
    for dx in dxs:
        c = copy.deepcopy(base)
        b = c["bathymetry"]
        if b["type"] == "synthetic":
            if nx0 is None:
                nx0, ny0, dx0 = int(b["nx"]), int(b["ny"]), float(b["dx"])
            fac = dx0 / dx
            b["nx"], b["ny"] = int(round(nx0 * fac)), int(round(ny0 * fac))
        b["dx"] = float(dx)
        c["output_dir"] = f"{prefix}_dx{int(dx)}"
        # waktu berjalan; snapshot tidak diperlukan untuk uji konvergensi
        c.setdefault("run", {})["snapshot_every_s"] = None
        tmp = f"{c['output_dir']}_cfg.json"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(c, f, indent=1)
        print(f"\n=== dx = {dx} m ===")
        run_from_config(tmp)
        folders.append(c["output_dir"])
    return folders


def analisis(folders, dxs):
    D = [baca_hasil(f) for f in folders]
    n = len(D)
    baris = []
    baris.append(f"Uji konvergensi grid, dx = {', '.join(str(int(x)) for x in dxs)} m (kasar -> halus)")
    baris.append("")
    baris.append("Medan eta_maks (rata-rata blok ke grid lebih kasar, hanya sel basah di kedua grid):")
    rm = []
    for k in range(n - 1):
        rms, mx, nsel = rms_selisih(D[k]["em"], D[k + 1]["em"], D[k]["h"], D[k + 1]["h"])
        rm.append(rms)
        baris.append(f"  {int(dxs[k])} m vs {int(dxs[k+1])} m : RMS = {rms:.4f} m | maks = {mx:.4f} m | {nsel} sel")
    if n == 3 and rm[1] > 0 and rm[0] > 0:
        p_f = math.log(rm[0] / rm[1]) / math.log(2.0)
        baris.append(f"  Orde konvergensi medan (dari rasio RMS): p = {p_f:.2f}")
        baris.append("  Catatan: eta_maks memuat fenomena tak mulus (gelombang pecah/dinding pantai); "
                     "p di bawah 2 pada medan penuh wajar.")
    baris.append("")
    if all(d["amat"] is not None for d in D) and n == 3:
        nama = [x for x in D[0]["amat"].dtype.names if x != "t_s"]
        baris.append("Titik amat (nilai pada tiga resolusi, p dan GCI pada resolusi halus):")
        baris.append(f"{'titik':<14}{'maks kasar':>11}{'sedang':>9}{'halus':>9}{'p':>7}{'GCI %':>8}   "
                     f"{'tiba kasar':>10}{'sedang':>8}{'halus':>8}")
        thr = 0.05
        csvrows = ["titik,maks_kasar,maks_sedang,maks_halus,p,GCI_persen,tiba_kasar_mnt,tiba_sedang_mnt,tiba_halus_mnt"]
        for nm in nama:
            mx, tb = [], []
            for d in D:
                t, e = d["amat"]["t_s"], d["amat"][nm]
                mx.append(float(e.max()))
                k = np.where(e >= thr)[0]
                tb.append(float(t[k[0]] / 60.0) if len(k) else float("nan"))
            p, gci = richardson(*mx)
            ps = f"{p:.2f}" if p is not None else "  -  "
            gs = f"{gci:.2f}" if gci is not None else "  -  "
            baris.append(f"{nm:<14}{mx[0]:>11.3f}{mx[1]:>9.3f}{mx[2]:>9.3f}{ps:>7}{gs:>8}   "
                         f"{tb[0]:>10.1f}{tb[1]:>8.1f}{tb[2]:>8.1f}")
            csvrows.append(f"{nm},{mx[0]:.4f},{mx[1]:.4f},{mx[2]:.4f},{ps.strip()},{gs.strip()},"
                           f"{tb[0]:.2f},{tb[1]:.2f},{tb[2]:.2f}")
        baris.append("")
        baris.append("'-' berarti nilai tidak monoton terhadap resolusi sehingga p dan GCI tidak dapat dihitung "
                     "(jangan dipaksakan; laporkan apa adanya).")
        with open("tabel_konvergensi_titik_amat.csv", "w", encoding="utf-8") as f:
            f.write("\n".join(csvrows) + "\n")
    teks = "\n".join(baris)
    with open("laporan_konvergensi.txt", "w", encoding="utf-8") as f:
        f.write(teks + "\n")
    print("\n" + teks)
    print("\nTersimpan: laporan_konvergensi.txt, tabel_konvergensi_titik_amat.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("config")
    g.add_argument("--dx", type=float, nargs=3, required=True, help="tiga dx (m), kasar -> halus, rasio 2")
    g.add_argument("--prefix", default="konv")
    g.add_argument("--analisis-saja", action="store_true")
    k = sub.add_parser("kk")
    k.add_argument("folder")
    k.add_argument("csv")
    a = ap.parse_args()
    if a.cmd == "grid":
        dxs = a.dx
        if not (abs(dxs[0] / dxs[1] - 2) < 1e-9 and abs(dxs[1] / dxs[2] - 2) < 1e-9):
            sys.exit("dx harus berurutan dengan rasio 2 (mis. 740 370 185)")
        folders = [f"{a.prefix}_dx{int(x)}" for x in dxs]
        if not a.analisis_saja:
            folders = jalankan_tiga(a.config, dxs, a.prefix)
        analisis(folders, dxs)
    else:
        cmd_kk(a.folder, a.csv)


if __name__ == "__main__":
    main()
