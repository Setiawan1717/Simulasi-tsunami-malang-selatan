# Program simulasi tsunami beda hingga eksplisit (`tsunami_fd.py`)

Luaran 1 proposal skripsi: *Simulasi Penjalaran Gelombang Tsunami Menuju Pesisir Malang Selatan akibat Gempa Megathrust Jawa Timur Menggunakan Metode Beda Hingga Eksplisit.*

## Isi folder
| Berkas | Fungsi |
|---|---|
| `tsunami_fd.py` | Program utama: model, skema numerik, sumber Okada, pemuat batimetri, pengendali simulasi |
| `verifikasi.py` | Lima uji verifikasi; menulis `laporan_verifikasi.txt` |
| `okada_test.py` | Pembanding Okada terhadap pustaka independen (pyrocko); dipakai oleh uji U5 |
| `contoh_config.json` | Contoh konfigurasi (DEMO, batimetri sintetis) |
| `laporan_verifikasi.txt` | Hasil uji verifikasi dari menjalankan `verifikasi.py` |

## Model dan skema
- Persamaan air dangkal nonlinear 2D bentuk fluks (η, M, N), gesekan dasar Manning (n = 0,025 secara bawaan).
- Grid selang-seling (staggered): η di pusat sel, M di tepi sel arah x, N di tepi sel arah y; η pada waktu kΔt, M dan N pada waktu (k+½)Δt (leap-frog, Goto dkk., 1997).
- Adveksi memakai beda upwind, gesekan semi-implisit, gradien tekanan beda terpusat.
- Langkah waktu dari syarat CFL: Δt ≤ Δx / √(2 g h_maks); program memakai Δt = Courant × batas itu (Courant bawaan 0,8) dan menolak Δt yang melanggar CFL.
- Sumber: deformasi vertikal Okada (1985) sebagai η(x, y, 0). Panjang, lebar, dan slip sesar dari Mw lewat Wells & Coppersmith (1994, sesar naik), M0 = 10^(1,5 Mw + 9,1), μ = 3 × 10^10 Pa. Bisa ditimpa dengan `L_km`, `W_km`, `slip_m` di konfigurasi.
- Batas domain: terbuka (radiasi Q_n = η √(g h), Reynolds 1978) atau dinding. Garis pantai = dinding vertikal.
- Luaran: η maksimum tiap sel, waktu tiba pertama (ambang bawaan 0,05 m), deret waktu di titik amat, snapshot η, volume air.

## Cara menjalankan
Kebutuhan: Python 3, `numpy`, `scipy`, `numba`; untuk batimetri GeoTIFF juga `rasterio` dan `pyproj`; `matplotlib` untuk gambar; `pyrocko` hanya untuk uji pembanding Okada (opsional).

Di Google Colab:
```
!pip install numba pyproj rasterio
# unggah tsunami_fd.py dan konfigurasi ke Colab, lalu:
!python tsunami_fd.py contoh_config.json
```
Uji verifikasi: `python verifikasi.py` (sekitar 10 detik).

### Memakai data BATNAS sendiri
Di konfigurasi ganti bagian `bathymetry` menjadi
```
"bathymetry": {"type": "geotiff", "path": "batnas.tif", "bbox_lonlat": [110.5, -12.0, 114.5, -8.0], "dx": 185.0}
```
Raster dibaca sebagai elevasi (laut negatif), diproyeksikan ke UTM 49S (EPSG:32749), lalu h = −elevasi. Isi `center_lonlat` (pusat bidang sesar) dan `gauges` (titik amat, `lonlat`) dengan koordinat nyata. **Letak sesar, kedalaman pusat sesar, dan titik amat di `contoh_config.json` hanya contoh agar program berjalan; belum mewakili Malang Selatan.** Kedua hal itu harus kamu tentukan dari literatur (mis. Widiyantoro dkk., 2020).

### Peta dan tabel hasil (luaran 2 dan 3)
Setelah `tsunami_fd.py` selesai, buat peta tinggi gelombang maksimum, peta waktu tiba, profil sepanjang pantai, deret waktu, dan tabel titik amat:
```
python peta_hasil.py hasil_demo --config contoh_config.json
```
Keluaran ada di `hasil_demo/gambar/`: `peta_eta_maks.png`, `peta_waktu_tiba.png`, `profil_pantai.png`, `deret_waktu_titik_amat.png`, `tabel_titik_amat.csv`, `ringkasan_luaran.txt`. Waktu tiba didefinisikan sebagai saat pertama muka air mencapai ambang (default 0,05 m) ke atas; tabel titik amat juga mencatat gangguan pertama (sering berupa lembah) di kolom terpisah. Gambar dari folder `hasil_demo` hanya contoh sintetis, bukan hasil Malang Selatan.

### Konvergensi grid dan validasi K, kappa (luaran 4)
```
python konvergensi.py grid konfigurasi.json --dx 740 370 185        # tiga resolusi, kasar ke halus (rasio 2)
python konvergensi.py kk hasil_folder pengamatan.csv                # K dan kappa (Aida, 1978)
```
`grid` menjalankan skenario tiga kali lalu menulis `laporan_konvergensi.txt` dan `tabel_konvergensi_titik_amat.csv`: selisih RMS medan eta_maks antar-resolusi, orde pengamatan p, GCI (Roache) di titik amat, dan perbandingan waktu tiba. Bila nilai tidak monoton terhadap resolusi, p dan GCI tidak dihitung dan ditandai `-`. `kk` membaca `pengamatan.csv` (lihat `pengamatan_template.csv`; kolom `nama,x_m,y_m,tinggi_obs_m` atau `nama,lon,lat,tinggi_obs_m`) dan menghitung K dan kappa dengan kriteria 0,8 < K < 1,2 dan kappa < 1,45. **Data pengamatan (run-up survei atau marigram) harus kamu ambil dari literatur; program tidak menyediakannya.**

## Hasil uji verifikasi (dijalankan di mesin pengembang, 15–16 Desember 2026)
| Uji | Hasil |
|---|---|
| U1 kecepatan gelombang (h = 200, 1000, 4000 m) | selisih terhadap √(g h): −0,021 % untuk ketiganya; amplitudo puncak 0,500 m seperti analitik |
| U2 kekekalan massa (basin tertutup, nonlinear, gesekan, pulau) | simpangan volume relatif maksimum 2,4 × 10⁻¹⁶ |
| U3 hukum Green (h₁ = 1820 m → h₂ = 380 m) | η₂/η₁ = 1,4813 vs Green 1,4794 (selisih +0,13 %) |
| U4 konvergensi grid (500, 250, 125 m) | orde pengamatan p = 2,00 |
| U5 Okada | pola angkat/turun benar; cocok dengan pyrocko sampai 4,6 × 10⁻¹⁴ m pada 6 geometri sesar |

Rincian lengkap ada di `laporan_verifikasi.txt`. Uji U1–U4 memakai kasus sintetis sederhana, jadi menunjukkan skema bekerja benar, bukan bahwa hasil untuk Malang Selatan sudah divalidasi. Validasi terhadap penelitian terdahulu (K dan κ) belum dilakukan.

## Perkiraan waktu hitung
Pada 2 inti CPU (mesin pengembang), throughput terukur sekitar 6 × 10⁷ sel-langkah per detik. Untuk grid sekitar 2400 × 2400 sel (Δx = 185 m), Δt = 0,4 s, durasi 3 jam, perkiraannya sekitar 40–60 menit per skenario. Ini perkiraan; waktu di Colab dapat berbeda. Memori sekitar 1 GB.

## Keterbatasan
- Tidak ada inundasi di darat (sel dengan h < 1 m dianggap darat/dinding); tinggi gelombang dibaca di perairan dangkal.
- Tidak ada efek Coriolis, pasang surut, atau dispersi.
- Deformasi dasar laut diberikan seketika; hanya komponen vertikal Okada yang dipakai.
- Arah strike diukur dari utara kisi UTM (konvergensi kisi diabaikan).
- Suku adveksi silang memakai bentuk upwind tak-konservatif; massa tetap kekal (uji U2), tetapi momentum tidak dijamin kekal pada gelombang yang sangat nonlinear.
- Batas terbuka radiasi orde pertama dapat memantulkan sedikit gelombang yang datang miring.
