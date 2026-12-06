# %% [markdown]
# # Segmentasi Ketahanan Digital terhadap Ancaman Penipuan Online pada Responden Dewasa di Kota Batam
# ### Algoritma K-Means (segmentasi) dan C4.5 (klasifikasi / penjelasan segmen)
#
# **Alur notebook:** load data mentah → audit kualitas data → preprocessing & skoring → statistik deskriptif →
# uji validitas/reliabilitas → **K-Means** (pemilihan *k* multi-kriteria + uji stabilitas) → profil segmen & uji hubungan →
# **C4.5 asli (gain ratio + pruning)** dengan *nested cross-validation*, baseline, dan uji permutasi → ringkasan.
#
# **Cara menjalankan:** jalankan dari folder `code/` (path relatif ke `../dataset/`). Di Google Colab: buka notebook ini lewat tab GitHub, lalu *Run all*
# (sel persiapan akan mengkloning repositori). Seluruh keluaran (tabel di `results/`, gambar di `figures/`, data olahan di `dataset/processed/`) dibuat otomatis.

# %% [markdown]
# ## Persiapan lingkungan (Google Colab)
# Sel ini hanya aktif di Google Colab: repositori dikloning agar folder `dataset/` tersedia. Di komputer lokal sel ini dilewati.

# %%
import os, subprocess, sys
REPO_URL = "https://github.com/Sheren-M/DM2026-Kelompok04-KetahananDigital.git"
if "google.colab" in sys.modules and not os.path.exists("../dataset/raw"):
    if not os.path.exists("DM2026-Kelompok04-KetahananDigital"):
        subprocess.run(["git", "clone", "-q", REPO_URL], check=True)
    os.chdir("DM2026-Kelompok04-KetahananDigital/code")
print("Mode Google Colab" if "google.colab" in sys.modules else "Mode lokal (path relatif ke ../dataset/)")

# %% [markdown]
# ## 0. Konfigurasi & reprodusibilitas

# %%
import sys, re, os, warnings, itertools
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy, sklearn
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, silhouette_samples, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, GridSearchCV, permutation_test_score
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin, clone

warnings.filterwarnings("ignore")
SEED = 42
KEY = {}   # angka kunci yang disimpan ke results/ringkasan_statistik.csv (dipakai naskah)
np.random.seed(SEED)

# Path relatif: jalan dari code/ ataupun dari root repositori
ROOT = Path("..") if (Path("..") / "dataset").exists() else Path(".")
RAW_FILE = ROOT / "dataset/raw/data_responden_ketahanan_digital_batam.csv"
PROC = ROOT / "dataset/processed"; FIG = ROOT / "figures"; RES = ROOT / "results"
for d in (PROC, FIG, RES): d.mkdir(parents=True, exist_ok=True)

# Fallback Google Colab: unggah CSV bila repositori belum di-clone
if not RAW_FILE.exists() and "google.colab" in sys.modules:
    from google.colab import files
    up = files.upload(); RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    Path(RAW_FILE).write_bytes(next(iter(up.values())))

# Gaya grafik (palet Okabe-Ito: aman bagi buta warna)
C_LOW, C_HIGH, C_GREY = "#E69F00", "#0072B2", "#6B7280"
SEG_COL = {"Ketahanan Sedang": C_LOW, "Ketahanan Tinggi": C_HIGH}
# Terjemahan label HANYA untuk teks pada gambar (data dan tabel tetap berbahasa Indonesia)
TR = {"Ketahanan Sedang": "Moderate Resilience", "Ketahanan Tinggi": "High Resilience",
      "Rendah": "Low", "Sedang": "Medium", "Tinggi": "High", "Aman penuh": "Fully secure", "Ada kerentanan": "Vulnerable",
      "18-24 tahun": "18-24 yrs", "25-34 tahun": "25-34 yrs", "35-44 tahun": "35-44 yrs", "45-54 tahun": "45-54 yrs", "55 tahun ke atas": "55+ yrs",
      "Perempuan": "Female", "Laki-laki": "Male", "SMP/sederajat": "Junior high", "SMA/SMK/sederajat": "Senior high/vocational", "Diploma": "Diploma",
      "S1": "Bachelor's", "S2": "Master's", "S3": "Doctorate", "Lainnya": "Other", "Karyawan Swasta": "Private sector employee",
      "Pelajar/Mahasiswa": "Student", "Wiraswasta/Pedagang": "Self-employed/trader", "Ibu Rumah Tangga": "Homemaker",
      "Pekerja Lepas/Freelancer": "Freelancer", "Belum Bekerja": "Not yet working", "Tidak pernah": "Never",
      "Jarang (1-2 kali sebulan)": "Rarely (1-2/month)", "Kadang-kadang (3-5 kali sebulan)": "Sometimes (3-5/month)",
      "Sering (6-10 kali sebulan)": "Often (6-10/month)", "Sangat sering (lebih dari 10 kali sebulan)": "Very often (>10/month)",
      "Acak (proporsi kelas)": "Random (class proportions)", "Random Forest (acuan)": "Random Forest (reference)",
      "Regresi Logistik (acuan)": "Logistic Regression (reference)"}
def tr(s): return TR.get(s, s)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
def savefig(name):
    plt.savefig(FIG / name); plt.show()

print(f"Python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} | scipy {scipy.__version__} | scikit-learn {sklearn.__version__}")
print("Dataset mentah:", RAW_FILE.resolve())

# %% [markdown]
# ## 1. Muat data mentah & audit kualitas data
# Audit dilakukan **sebelum** pembersihan agar setiap keputusan (mis. mengeluarkan responden non-Batam) terdokumentasi dan dapat dilaporkan pada bagian Metode.

# %%
raw = pd.read_csv(RAW_FILE)
print("Dimensi data mentah:", raw.shape)

kol_kosong = [c for c in raw.columns if raw[c].isna().all()]
print("Kolom yang sepenuhnya kosong (artefak Google Form, dibuang):", kol_kosong)

audit = {
    "Jumlah baris mentah": len(raw),
    "Persetujuan (informed consent) = setuju": int(raw["Persetujuan mengikuti penelitian"].str.contains("bersedia", na=False).sum()),
    "Domisili Batam (Q1 = Ya)": int((raw.iloc[:, 2] == "Ya").sum()),
    "Non-Batam / keluar dari kuesioner (dikeluarkan)": int((raw.iloc[:, 2] != "Ya").sum()),
    "Baris dengan missing value (setelah dibuang kolom kosong)": int(raw.drop(columns=kol_kosong).isna().any(axis=1).sum()),
}
rentang = pd.to_datetime(raw["Cap waktu"], format="%d/%m/%Y %H:%M:%S")
audit["Periode pengumpulan data"] = f"{rentang.min():%d %b %Y} s.d. {rentang.max():%d %b %Y}"
audit = pd.Series(audit, name="Nilai"); display(audit.to_frame()); audit.to_csv(RES / "audit_data.csv")

# %% [markdown]
# ## 2. Preprocessing
# 1. Penyeragaman nama kolom (`Q1`–`Q30`) dan penyimpanan **kamus pertanyaan** (untuk lampiran jurnal).
# 2. Filter responden berdomisili di Batam; penghapusan kolom identitas/waktu (anonimisasi).
# 3. Cek duplikat dan pola *straight-lining* (jawaban Likert identik pada semua butir, indikator responden tidak serius).

# %%
rename = {c: f"Q{int(m.group(1))}" for c in raw.columns if (m := re.match(r"^(\d+)\.\s", c))}
kamus = pd.Series({v: k for k, v in rename.items()}, name="Teks pertanyaan")
kamus.sort_index(key=lambda s: s.str[1:].astype(int)).to_csv(RES / "kamus_pertanyaan.csv")

df = raw[list(rename)].rename(columns=rename)
df = df[df["Q1"] == "Ya"].drop(columns="Q1").reset_index(drop=True)
df.insert(0, "ID", np.arange(1, len(df) + 1))
print("Responden analisis (valid):", len(df), "| missing value:", int(df.isna().sum().sum()), "| duplikat baris:", int(df.drop(columns="ID").duplicated().sum()))

LIKERT_ALL = [f"Q{i}" for i in range(12, 25)]
num = df[LIKERT_ALL].apply(lambda s: s.astype(str).str[0].astype(int))
straight = num.nunique(axis=1) == 1
print(f"Straight-lining (13 butir identik): {int(straight.sum())} responden"); KEY["straight_lining_n"] = int(straight.sum())
print("Catatan: butir Q17/Q20/Q23 bernada terbalik, sehingga jawaban konsisten sungguhan tidak akan identik di semua butir -> responden ini ditandai, bukan dibuang.")
print("Jumlah responden dengan <=2 nilai unik pada 13 butir:", int((num.nunique(axis=1) <= 2).sum()))

# %% [markdown]
# ### 2.1 Skoring butir Likert (Q12–Q24)
# Skala 1–5. Butir bernada negatif (**Q17, Q20, Q23**) dibalik (6 − skor) sehingga *semua butir searah: makin tinggi = makin aman*.

# %%
REVERSE = ["Q17", "Q20", "Q23"]
L = num.copy()
for c in REVERSE: L[c] = 6 - L[c]
print("Rentang nilai tiap butir:", int(L.min().min()), "-", int(L.max().max()))

# %% [markdown]
# ### 2.2 Skoring skenario (Q25–Q30) — rubrik eksplisit
# Perbaikan: pemetaan jawaban→skor memakai **kamus eksak** (bukan `startswith`) dan dilengkapi `assert` agar tidak ada jawaban yang diam-diam terhitung 0.
# Skor: **2** = tindakan aman (menolak/memverifikasi lewat kanal resmi), **1** = ragu/masih berinteraksi dengan penipu (belum aman, belum fatal), **0** = tindakan berisiko (membocorkan data/uang).

# %%
RUBRIK = {
 "Q25": {"Mengabaikan atau melaporkan pesan dan memeriksa informasi melalui sumber resmi.": 2,
         "Membuka tautan terlebih dahulu untuk memastikan apakah hadiah tersebut benar.": 1,
         "Mengisi data pribadi sesuai petunjuk agar hadiah dapat diklaim.": 0},
 "Q26": {"Menolak memberikan OTP, mengakhiri panggilan, dan menghubungi bank melalui saluran resmi.": 2,
         "Meminta penjelasan lebih lanjut sebelum memutuskan memberikan informasi.": 1},
 "Q27": {"Tidak mengunduh file dan memeriksa status paket melalui aplikasi atau layanan resmi.": 2,
         "Menanyakan identitas kurir terlebih dahulu melalui percakapan tersebut.": 1,
         "Mengunduh dan membuka file APK agar dapat melihat informasi paket.": 0},
 "Q28": {"Menolak tautan tersebut dan melakukan transaksi hanya melalui sistem pembayaran resmi marketplace.": 2,
         "Meminta penjual menjelaskan alasan pembayaran harus dilakukan di luar aplikasi.": 1,
         "Melakukan transfer melalui tautan yang diberikan penjual.": 0},
 "Q29": {"Menghubungi teman melalui nomor yang sudah dikenal atau saluran lain untuk memastikan identitasnya.": 2,
         "Menanyakan informasi tambahan melalui percakapan WhatsApp tersebut.": 1,
         "Langsung mengirim uang karena merasa perlu membantu teman.": 0},
 "Q30": {"Tidak menyetor, lalu memblokir atau melaporkan akun tersebut.": 2,
         "Meminta bukti atau penjelasan lebih lanjut sebelum memutuskan.": 1},
}
SKEN = list(RUBRIK)
S = pd.DataFrame(index=df.index)
for q, m in RUBRIK.items():
    unmapped = set(df[q].unique()) - set(m)
    assert not unmapped, f"Jawaban {q} belum ada di rubrik: {unmapped}"
    S[q] = df[q].map(m).astype(int)
S["Total_Skenario"] = S[SKEN].sum(axis=1)

rubrik_tbl = pd.DataFrame([(q, j[:70] + ("…" if len(j) > 70 else ""), s, int((df[q] == j).sum()))
                           for q, m in RUBRIK.items() for j, s in m.items()],
                          columns=["Skenario", "Jawaban (dipotong)", "Skor", "n"])
rubrik_tbl.to_csv(RES / "rubrik_skenario.csv", index=False); display(rubrik_tbl)

# %% [markdown]
# ### 2.3 Label tingkat ketahanan (target Model B)
# Total skenario (0–12) sangat condong ke kanan (*ceiling effect*: mayoritas responden menjawab aman pada semua skenario), sehingga pemotongan memakai **nilai absolut** yang bermakna, bukan persentil:
# **12 = Tinggi** (aman pada semua skenario), **11 = Sedang** (satu kali ragu), **≤10 = Rendah** (dua atau lebih keputusan tidak sepenuhnya aman). Ukuran kelas dicek terhadap saran dosen (≈30 data per kelas).
# Sebagai *sensitivity analysis* disediakan juga label biner (`Aman penuh` vs `Ada kerentanan`).

# %%
def label3(x): return "Tinggi" if x == 12 else ("Sedang" if x == 11 else "Rendah")
S["Label"] = S["Total_Skenario"].apply(label3)
S["Label_Biner"] = np.where(S["Total_Skenario"] == 12, "Aman penuh", "Ada kerentanan")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
vc = S["Total_Skenario"].value_counts().sort_index()
ax[0].bar(vc.index, vc.values, color=[C_HIGH if i == 12 else (C_GREY if i == 11 else C_LOW) for i in vc.index])
ax[0].set_xlabel("Total scenario score (0–12)"); ax[0].set_ylabel("Number of respondents"); ax[0].set_title("Distribution of scenario scores")
for x, y in vc.items(): ax[0].text(x, y + 1, y, ha="center", fontsize=8)
vl = S["Label"].value_counts().reindex(["Rendah", "Sedang", "Tinggi"])
ax[1].bar([tr(i) for i in vl.index], vl.values, color=[C_LOW, C_GREY, C_HIGH]); ax[1].set_title("Resilience label (Model B target)")
for i, v in enumerate(vl.values): ax[1].text(i, v + 1, f"{v} ({v/len(S)*100:.1f}%)", ha="center", fontsize=8)
plt.tight_layout(); savefig("fig01_distribusi_skenario.png")
print(S["Label_Biner"].value_counts().to_string())

# %% [markdown]
# ### 2.4 Pengkodean fitur demografis
# Variabel **ordinal** (usia, pendidikan, durasi internet, frekuensi transaksi) diberi kode urut agar pohon C4.5 dapat memakai ambang (≤) — lebih ringkas dan bermakna daripada *one-hot*.
# Variabel **nominal** (jenis kelamin, pekerjaan, kecamatan, dll.) tetap kategorikal (C4.5 melakukan *multiway split*). Kategori jarang (< 10 data) digabung agar tidak terjadi *overfitting* pada cabang kecil.

# %%
ORD = {
 "Q2": ["18-24 tahun", "25-34 tahun", "35-44 tahun", "45-54 tahun", "55 tahun ke atas"],
 "Q7": ["Kurang dari 2 jam", "2-4 jam > 2 sampai kurang dari 4 jam", "4-6 jam > 4 sampai kurang dari 6 jam",
        "6-8 jam > 6 sampai kurang dari 8 jam", "8-10 jam > 8 sampai 10 jam", "Lebih dari 10 jam"],
 "Q8": ["Tidak pernah", "Jarang (1-2 kali sebulan)", "Kadang-kadang (3-5 kali sebulan)",
        "Sering (6-10 kali sebulan)", "Sangat sering (lebih dari 10 kali sebulan)"],
}
for q, urut in ORD.items():
    assert set(df[q]) <= set(urut), f"kategori {q} tidak dikenali: {set(df[q]) - set(urut)}"
ord_df = pd.DataFrame({f"{q}_ord": df[q].map({v: i for i, v in enumerate(urut)}) for q, urut in ORD.items()})
def gabung_langka(s, min_n=10, nama="Lainnya"):
    vc = s.value_counts(); return s.where(~s.isin(vc[vc < min_n].index), nama)
Q4_GRUP = {"SMP/sederajat": "SMP/SMA", "SMA/SMK/sederajat": "SMP/SMA", "Diploma": "Diploma-S3", "S1": "Diploma-S3",
           "S2": "Diploma-S3", "S3": "Diploma-S3", "Lainnya": "Lainnya"}
nom_df = pd.DataFrame({"Q3": df["Q3"], "Q4": df["Q4"].map(Q4_GRUP), "Q5": gabung_langka(df["Q5"]), "Q6": gabung_langka(df["Q6"], nama="Kecamatan lain"),
                       "Q9": df["Q9"], "Q10": df["Q10"], "Q11": gabung_langka(df["Q11"])})
print("Ordinal dikodekan 0,1,2,... mengikuti urutan kategori pada kamus ORD. Pendidikan (Q4) dikelompokkan nominal: SMP/SMA, Diploma-S3, Lainnya.")
for c in nom_df: print(c, dict(nom_df[c].value_counts()))

# %% [markdown]
# ## 3. Statistik deskriptif
# ### 3.1 Profil responden (Q2–Q6) dan kebiasaan digital (Q7–Q11)

# %%
def tabel(col, nama, urut=None):
    t = df[col].value_counts()
    if urut: t = t.reindex(urut).dropna().astype(int)
    out = pd.DataFrame({"Kategori": t.index, "Jumlah": t.values, "Persen (%)": (t.values / len(df) * 100).round(1)})
    out.insert(0, "Variabel", nama); return out
profil = pd.concat([tabel("Q2", "Usia", ORD["Q2"]), tabel("Q3", "Jenis kelamin"), tabel("Q4", "Pendidikan", ["SMP/sederajat", "SMA/SMK/sederajat", "Diploma", "S1", "S2", "S3", "Lainnya"]),
                    tabel("Q5", "Pekerjaan"), tabel("Q6", "Kecamatan"), tabel("Q7", "Durasi internet/hari", ORD["Q7"]),
                    tabel("Q8", "Frekuensi transaksi online", ORD["Q8"]), tabel("Q9", "Menerima pesan mencurigakan"),
                    tabel("Q10", "Pengalaman penipuan"), tabel("Q11", "Modus yang ditemui")], ignore_index=True)
profil.to_csv(RES / "tabel_profil_responden.csv", index=False)
print(profil.to_string(index=False))

# %%
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, (q, nm, urut) in zip(axes.ravel(), [("Q2", "Age", ORD["Q2"]), ("Q3", "Gender", None), ("Q4", "Education", None),
                                          ("Q5", "Occupation", None), ("Q6", "District", None), ("Q8", "Online transaction frequency", ORD["Q8"])]):
    t = df[q].value_counts(); t = t.reindex(urut) if urut else t
    t = t.iloc[::-1]; ax.barh([tr(s)[:28] for s in t.index], t.values / len(df) * 100, color=C_HIGH)
    ax.set_title(nm); ax.set_xlabel("% of respondents")
    for i, v in enumerate(t.values): ax.text(v / len(df) * 100 + .5, i, f"{v}", va="center", fontsize=8)
plt.tight_layout(); savefig("fig02_profil_responden.png")

# %% [markdown]
# ### 3.2 Distribusi skor kebiasaan dan korelasi antarbutir (Spearman)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
tot13 = L.sum(axis=1)
ax[0].hist(tot13, bins=15, color=C_HIGH, edgecolor="white"); ax[0].axvline(tot13.mean(), color="k", ls="--", lw=1)
ax[0].set_title("Distribution of total Likert score (13 items)"); ax[0].set_xlabel("Total score"); ax[0].set_ylabel("Number of respondents")
ax[0].text(tot13.mean() + .5, ax[0].get_ylim()[1] * .92, f"mean {tot13.mean():.1f}", fontsize=8)
sns.heatmap(L.corr(method="spearman"), ax=ax[1], cmap="RdBu_r", center=0, vmin=-.4, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7},
            cbar_kws={"label": "Spearman ρ"}); ax[1].set_title("Inter-item correlation (after reverse scoring)")
plt.tight_layout(); savefig("fig03_korelasi_butir.png")
