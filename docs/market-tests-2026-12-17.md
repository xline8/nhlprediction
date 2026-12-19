# Uji Pasar NHL Baru — Tembakan (SOG) dan Gol Babak 1
Tanggal uji: 17 Desember 2026. Produksi dan laporan tidak diubah; ini hanya laporan uji.

## Cara uji (simple)
- Prediksi dibuat hanya dari data sebelum laga (tidak mengintip hasil).
- Periode uji utama: musim 2025/26 + awal 2026/27, n=1.628 laga. Musim 2024/25 dipakai pembanding.
- "Janji vs nyata": rata-rata peluang yang dijanjikan model dibanding kejadian sebenarnya. Selisih kecil = jujur.
- "Skor kesalahan (log loss)": makin kecil makin bagus. Dibandingkan dengan tebakan naif (rata-rata liga saja, tanpa melihat timnya).

## 1. Tembakan ke gawang (Shots On Goal) — LAYAK TAYANG
Perkiraan tembakan dari rata-rata 10 laga terakhir tiap tim (menyerang + lawan kebobolan tembakan), peluang Over/Under dari Poisson. Tembakan dihitung waktu normal saja (3 babak).

| Pasar | Janji Over | Nyata Over | Selisih | Sisi pilihan: janji → kena | Skor kesalahan model vs naif |
|---|---:|---:|---:|---|---|
| Total ≥ 52 tembakan (garis 51,5) | 65,8% | 64,4% | -1,4 poin | 66,8% → 65,2% | 0,641 vs 0,706 |
| Total ≥ 57 tembakan (garis 56,5) | 40,4% | 38,9% | -1,5 poin | 62,3% → 61,4% | 0,659 vs 0,720 |
| Per tim ≥ 28 (garis 27,5), dengan koreksi kandang/tandang | kandang 52,2% / tandang 45,3% | 50,0% / 42,9% | -2,2 / -2,4 poin | ±60% → ±60-61% | 0,665 / 0,659 vs 0,726 / 0,715 |

- Musim pembanding 2024/25 hasilnya searah (selisih -0,6 dan -1,2 poin).
- Vonis: **layak ditambahkan** ke laporan, total maupun per tim. Model jelas lebih pintar dari tebakan rata-rata liga, dan janjinya hanya meleset sekitar 1-2 poin (sedikit terlalu yakin ke Over, jadi harga minimal sebaiknya diberi bantalan kecil).
- Catatan: per tim wajib pakai koreksi kandang/tandang (tim kandang menembak lebih banyak; tanpa koreksi janji tim tandang meleset -6,8 poin).
- Catatan settlement: uji ini memakai tembakan waktu normal. Perlu dipastikan pasar bandar menghitung perpanjangan waktu atau tidak sebelum dijadikan pick.

## 2. Gol babak 1 — TIDAK LAYAK sebagai pick
Peluang dari perkiraan gol model v4 × pangsa babak 1 beku 29,5%, Poisson.

| Pasar | Janji Over | Nyata Over | Selisih | Skor kesalahan model vs naif |
|---|---:|---:|---:|---|
| Total gol babak 1 ≥ 2 (garis 1,5) | 52,7% | 54,8% | +2,0 poin | 0,688 vs 0,689 |
| Total gol babak 1 ≥ 1 (garis 0,5) | 82,9% | 82,7% | -0,1 poin | 0,461 vs 0,460 |
| Tim kandang mencetak gol di babak 1 | 59,4% | 60,0% | +0,6 poin | 0,669 vs 0,673 |
| Tim tandang mencetak gol di babak 1 | 57,7% | 58,9% | +1,2 poin | 0,678 vs 0,678 |

- Janjinya jujur (selisih kecil), tapi model hampir tidak bisa membedakan laga mana yang akan ramai di babak 1: peluangnya berkumpul di 48-55% untuk hampir semua laga, dan skor kesalahannya praktis sama dengan tebakan rata-rata liga.
- Vonis: **tidak layak jadi pick**. Boleh ditampilkan sebagai info saja ("peluang ada gol babak 1 sekitar 83%"), tapi jangan dijadikan rekomendasi karena tidak ada keunggulan dibanding tebakan biasa. Satu-satunya yang sedikit berguna: tim kandang mencetak gol di babak 1, itupun lemah.

## Kesimpulan
1. Tembakan (SOG): tambahkan — total dan per tim (dengan koreksi kandang/tandang), bantalan kecil pada harga minimal.
2. Gol babak 1: jangan jadikan pick; info saja bila mau.
