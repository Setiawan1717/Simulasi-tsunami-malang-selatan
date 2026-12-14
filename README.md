# Simulasi Tsunami Malang Selatan

Proyek Fisika Komputasi Lanjut: persamaan air dangkal linear 2D, `d2(eta)/dt2 = div(g h grad(eta))`,
diselesaikan dengan skema beda hingga eksplisit pada domain 200 km x 150 km.

Batimetri diidealisasi (lereng linear 4000 m ke 20 m), bukan data survei.

## Menjalankan

    pip install numpy matplotlib pillow
    python simulasi_tsunami.py

Inti FDM disusun dengan bantuan AI (Claude).

## Keluaran

`validasi.png`, `cuplikan.png`, `maksimum.png`, `stasiun.png`, `tsunami.gif`,
serta galat validasi dan uji konvergensi di terminal.

## Versi batimetri asli

    python simulasi_batimetri.py

Data: ETOPO 2022 (NOAA NCEI), diambil lewat ERDDAP NOAA, disimpan di `data/batimetri.npz`.
Sumber gempa masih idealisasi dan model linear tidak menghitung genangan di darat,
sehingga hasilnya untuk pembelajaran, bukan untuk mitigasi bencana. Hasil ada di `hasil_batimetri/`.
