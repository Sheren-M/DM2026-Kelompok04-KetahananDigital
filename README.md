# Digital Resilience Segmentation Against Online Fraud Threats Among Adult Respondents in Batam City Using K-Means and C4.5 Algorithms

*Judul (Indonesia): Segmentasi Ketahanan Digital terhadap Ancaman Penipuan Online pada Responden Dewasa di Kota Batam Menggunakan Algoritma K-Means dan C4.5*

**Mata kuliah:** Data Mining 2026 · **Kelompok:** 04  
**Anggota:** Novia (NIM 2024133015, *corresponding author*) · Sheren Maybeline (NIM 2024133001)  
**Dosen pengampu:** Masparudin, S.Kom., M.Kom.  
**Program studi:** Teknik Perangkat Lunak, Fakultas Komputer, Universitas Universal (UVERS), Batam  
**Jurnal tujuan:** Journal of Digital Ecosystem for Natural Sustainability (JoDENS), https://journal.uvers.ac.id/index.php/jodens  
**Kontak:** nvia1538@gmail.com

## Abstrak
Besides the factors affecting online transactions, a person’s decision-making process can also influence his/ her susceptibility to online frauds. This study tries to identify and describe different levels of digital resilience to online fraud for adults in Batam City and then uses a decision tree method to predict the identified levels of digital resilience. An online questionnaire was created to collect data from 160 valid online respondents. Information about 12 valid online defensive behaviours and 6 online fraud scenarios were also obtained. Two online user groups were identified through K-Means clustering; Moderate Resilience (62 respondents) and High Resilience (98 respondents). The average silhouette coefficient for the 2 groups was 0.274 showing a weak clustering structure. Following Holm correction for family wise error rate, age, occupation and level of online transaction activity were found to significantly differ between the 2 online user groups. A C4.5 decision tree was manually constructed to predict which group an online respondent belonged to. Despite only a marginal improvement in prediction performance compared to the majority baseline (balanced accuracy = 58.4% vs 50%), the 12 online defensive behaviours provided a superior description of the 2 online user groups (balanced accuracy = 84.4%). The most important online defence behaviour was protecting one-time passwords (OTPs). There are various educational implications for this study relating to online fraud prevention. Unfortunately, the research was limited by the relatively small number of online respondents who were conveniently available.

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
| K-Means | k = 2: Ketahanan Sedang (62) & Tinggi (98); silhouette 0,274 (struktur lemah), stabilitas ARI 0,92 |
| C4.5 penjelas segmen (Model C) | balanced acc 0,844 |
| C4.5 profil → segmen (A) | balanced acc 0,584 (baseline 0,500) |
| C4.5 → label skenario (B / B2) | 0,398 (baseline 0,333) / 0,582 (baseline 0,500) |

Detail: `results/` (tabel), `figures/` (gambar: `fig01`–`fig09` dari notebook; `ms_fig*_en` dipakai di naskah).

## Cara menjalankan
```bash
pip install -r code/requirements.txt
cd code && jupyter nbconvert --to notebook --execute analisis_ketahanan_digital_batam.ipynb
```
Di Google Colab: `!git clone <url-repo>`, `%cd <repo>/code`, lalu *Run all* (±5–8 menit; sel *nested CV* paling lama). Semua path relatif ke `dataset/`.
`build_notebook.py` & `cells_part*.py` hanya alat penyusun notebook, bukan bagian analisis.

## Struktur
`manuscript/` naskah JoDENS berbahasa Inggris (.docx = berkas submit; .pdf = hasil ekspor) · `code/` notebook + requirements · `dataset/` · `figures/` · `results/` · `submission/` bukti submit
