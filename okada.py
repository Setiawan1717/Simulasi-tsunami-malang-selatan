"""Perpindahan vertikal permukaan akibat sesar persegi (Okada, 1985), komponen dip-slip.

Sistem koordinat Okada: x searah jurus, y mendatar ke arah naik-kemiringan (up-dip),
titik asal di atas ujung tepi BAWAH sesar, d = kedalaman tepi bawah.
"""
import numpy as np

NU = 0.5   # mu/(lambda+mu) untuk padatan Poisson


def _suku(xi, eta, q, sd, cd):
    R = np.sqrt(xi**2 + eta**2 + q**2)
    X = np.sqrt(xi**2 + q**2)
    dt = eta * sd - q * cd                       # d~ pada Okada
    qR = q * R
    sudut = np.arctan(np.divide(xi * eta, qR, out=np.zeros_like(R), where=qR != 0))
    pembilang = eta * (X + q * cd) + X * (R + X) * sd
    penyebut = xi * (R + X) * cd
    I5 = NU * 2 / cd * np.arctan(np.divide(pembilang, penyebut, out=np.zeros_like(R),
                                           where=penyebut != 0))
    return dt * q / (R * (R + xi)) + sd * sudut - I5 * sd * cd


def uz_dipslip(x, y, d, delta, L, W, U):
    """Perpindahan vertikal (satuan sama dengan U). delta dalam derajat, 0 < delta < 90."""
    sd, cd = np.sin(np.radians(delta)), np.cos(np.radians(delta))
    x, y = np.asarray(x, float), np.asarray(y, float)
    p = y * cd + d * sd
    q = y * sd - d * cd
    f = (_suku(x, p, q, sd, cd) - _suku(x, p - W, q, sd, cd)          # notasi Chinnery
         - _suku(x - L, p, q, sd, cd) + _suku(x - L, p - W, q, sd, cd))
    return -U / (2 * np.pi) * f


if __name__ == "__main__":
    # Nilai uji terbitan Okada (1985), Tabel 2, kasus 2, sesar berhingga dip-slip
    uz = float(uz_dipslip(2.0, 3.0, 4.0, 70.0, 3.0, 2.0, 1.0))
    print(f"uz = {uz:.6e} (acuan -3.564e-02)")
    assert abs(uz - (-3.564e-2)) < 5e-6
    print("LULUS  Okada cocok dengan nilai uji")
