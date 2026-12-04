# Segmentasi Ketahanan Digital terhadap Ancaman Penipuan Online pada Responden Dewasa di Kota Batam Menggunakan Algoritma K-Means dan C4.5

**Mata kuliah:** Data Mining 2026 · **Kelompok:** 04  
**Anggota:** Sheren Maybeline (NIM 2024133001) · Novia (NIM 2024133015)  
**Jurnal tujuan:** Journal of Digital Ecosystem for Natural Sustainability (JoDENS), https://journal.uvers.ac.id/index.php/jodens · **Dosen pengampu:** Masparudin, S.Kom., M.Kom. · **Program studi:** Teknik Perangkat Lunak, Fakultas Komputer, Universitas Universal (UVERS), Batam · **Kontak:** sherenmw24@gmail.com

## Abstrak
Online fraud in Indonesia depends not only on technical weaknesses but also on how users decide when facing deception. This study segmented digital resilience against online fraud among adult respondents in Batam City and examined whether the segments can be explained and predicted using decision trees. An online questionnaire produced 160 valid responses, consisting of 12 valid protective behavior items and six fraud scenarios. K-Means was evaluated for two to seven clusters using silhouette, Davies-Bouldin, Calinski-Harabasz, and bootstrap stability, resulting in two segments: Moderate Resilience (62 respondents) and High Resilience (98 respondents). The silhouette coefficient was 0.274, indicating a weak cluster structure. Age, occupation, and online transaction frequency were associated with the segments after Holm correction. A C4.5 algorithm implemented from scratch was evaluated with nested cross-validation. Respondent profiles predicted the segments only slightly better than the majority baseline (balanced accuracy 0.584 versus 0.500), whereas the questionnaire items explained the segments with a balanced accuracy of 0.844, although this explanation is partly circular. Protecting one-time passwords was the most influential item. The findings can guide fraud prevention education, with limits from a small convenience sample.

## Repositori
https://github.com/Sheren-M/DM2026-Kelompok04-KetahananDigital

## Dataset
- **Sumber:** kuesioner Google Form yang disebar sendiri oleh peneliti, 23 Nov – 1 Des 2026; 161 respons, 160 valid (1 responden non-Batam dikeluarkan). Responden dewasa (≥ 18 tahun), persetujuan partisipasi (*informed consent*) tercatat pada setiap respons.
- **Privasi:** tidak ada nama atau e-mail (kolom e-mail kosong). Berkas olahan di `dataset/processed/` tidak memuat cap waktu.
- **Lisensi:** dataset dilisensikan **CC BY 4.0** (lihat `dataset/LICENSE.md`); kode dilisensikan **MIT** (lihat `LICENSE`). Pembuat data: Sheren Maybeline, Novia, dan Masparudin, S.Kom., M.Kom.
- `dataset/raw/` data mentah · `dataset/processed/data_bersih.csv` (skor & fitur) · `data_dengan_segmen.csv` (+ segmen K-Means).

## Metode
Validitas (CITC) & reliabilitas (Cronbach α) → K-Means (k dipilih dengan Silhouette, Davies–Bouldin, Calinski–Harabasz, Elbow, stabilitas bootstrap) → uji hubungan segmen (chi-square/permutasi, Cramér's V, koreksi Holm) → **C4.5 asli** (gain ratio + pruning; `code/c45.py`) dengan *nested* 5×10 CV, pembanding (majority, CART, RF, regresi logistik), uji Nadeau–Bengio dan uji permutasi.

## Ringkasan hasil
| | Hasil |
|---|---|
| Data valid / α (12 butir) | 160 / 0,850 |
| K-Means | k = 2: Ketahanan Sedang (62) & Tinggi (98); silhouette 0,274 (struktur lemah–wajar), stabilitas ARI 0,92 |
| C4.5 penjelas segmen (Model C) | balanced acc 0,844 |
| C4.5 profil → segmen (A) | balanced acc 0,584 (baseline 0,500) |
| C4.5 → label skenario (B / B2) | 0,398 (baseline 0,333) / 0,582 (baseline 0,500) |

Detail: `results/` (tabel), `figures/` (gambar).

## Cara menjalankan
```bash
pip install -r code/requirements.txt
cd code && jupyter nbconvert --to notebook --execute analisis_ketahanan_digital_batam.ipynb
```
Di Google Colab: `!git clone <url-repo>`, `%cd <repo>/code`, lalu *Run all* (±5–8 menit; sel *nested CV* paling lama). Semua path relatif ke `dataset/`.
`build_notebook.py` & `cells_part*.py` hanya alat penyusun notebook, bukan bagian analisis.

## Struktur
`manuscript/` naskah JoDENS (.docx = berkas submit; .pdf = hasil ekspor) · `code/` notebook + requirements · `dataset/` · `figures/` · `results/` · `submission/` bukti submit
