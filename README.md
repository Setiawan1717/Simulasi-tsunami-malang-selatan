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
