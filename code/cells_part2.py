# %% [markdown]
# ## 4. Uji validitas dan reliabilitas instrumen (Q12–Q24)
# * **Validitas:** korelasi butir–total terkoreksi (*corrected item-total correlation*, CITC) dibandingkan r tabel (α = 5 %, dua arah, df = n − 2). Butir dengan CITC < r tabel dikeluarkan dari analisis klaster.
# * **Reliabilitas:** Cronbach's α (acuan ≥ 0,70) beserta **selang kepercayaan 95 % (bootstrap)**, sebelum dan sesudah butir tidak valid dikeluarkan.

# %%
n = len(L); dfree = n - 2; tcrit = stats.t.ppf(0.975, dfree); r_tabel = tcrit / np.sqrt(dfree + tcrit ** 2)
def cronbach(d): k = d.shape[1]; return k / (k - 1) * (1 - d.var(ddof=1).sum() / d.sum(axis=1).var(ddof=1))
def alpha_ci(d, B=2000, seed=SEED):
    rng = np.random.default_rng(seed); a = [cronbach(d.iloc[rng.integers(0, len(d), len(d))]) for _ in range(B)]
    return np.percentile(a, [2.5, 97.5])
rows = []
for c in LIKERT_ALL:
    sisa = [x for x in LIKERT_ALL if x != c]; r = L[c].corr(L[sisa].sum(axis=1))
    rows.append({"Butir": c, "Pernyataan": kamus[c][4:70] + "…", "r hitung (CITC)": round(r, 3), "r tabel": round(r_tabel, 3),
                 "Valid?": "Valid" if r > r_tabel else "Tidak valid", "Alpha jika butir dihapus": round(cronbach(L[sisa]), 3)})
uji = pd.DataFrame(rows); uji.to_csv(RES / "uji_validitas_reliabilitas.csv", index=False); display(uji)

LIKERT = [c for c in LIKERT_ALL if uji.set_index("Butir").loc[c, "Valid?"] == "Valid"]
dibuang = sorted(set(LIKERT_ALL) - set(LIKERT))
a13, a12 = cronbach(L[LIKERT_ALL]), cronbach(L[LIKERT]); ci13, ci12 = alpha_ci(L[LIKERT_ALL]), alpha_ci(L[LIKERT])
print(f"n = {n}, r tabel (5%, dua arah) = {r_tabel:.3f}")
print(f"Butir tidak valid dikeluarkan: {dibuang} -> {len(LIKERT)} butir dipakai")
print(f"Cronbach's alpha 13 butir = {a13:.3f} (95% CI {ci13[0]:.3f}-{ci13[1]:.3f})")
print(f"Cronbach's alpha {len(LIKERT)} butir = {a12:.3f} (95% CI {ci12[0]:.3f}-{ci12[1]:.3f})")
KEY.update(r_tabel=round(r_tabel, 4), alpha13=a13, alpha13_lo=ci13[0], alpha13_hi=ci13[1], alpha12=a12, alpha12_lo=ci12[0], alpha12_hi=ci12[1])
weak = uji[(uji['r hitung (CITC)'] < .30) & (uji['Valid?'] == 'Valid')]['Butir'].tolist()
print("Butir valid tetapi CITC < 0,30 (dipertahankan, dicatat sebagai catatan kehati-hatian):", weak)

# %% [markdown]
# ## 5. Dataset olahan (anonim)
# Kolom waktu (*Cap waktu*) dan kolom e-mail **tidak** disertakan sehingga tidak ada data yang dapat mengidentifikasi responden.

# %%
data = pd.concat([df[["ID", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11"]], L.add_suffix("") , S], axis=1)
data["Total_Kebiasaan"] = L[LIKERT].sum(axis=1)
data = pd.concat([data, ord_df], axis=1)
data.to_csv(PROC / "data_bersih.csv", index=False)
print("Disimpan:", (PROC / "data_bersih.csv"), data.shape)

# %% [markdown]
# ## 6. K-Means: pemilihan jumlah klaster *k*
# Perbaikan dari versi awal (yang hanya memakai Elbow + Silhouette): *k* ditentukan **multi-kriteria**:
# 1. **Silhouette** (↑), 2. **Davies–Bouldin** (↓), 3. **Calinski–Harabasz** (↑), 4. **Elbow/WCSS**,
# 5. **Stabilitas bootstrap** (rerata *Adjusted Rand Index* antara klaster penuh dan klaster hasil resampling; ≥ 0,75 = stabil), 6. **Ukuran klaster terkecil** (acuan dosen: ± 30 data).
# Fitur distandardisasi (z-score) agar setiap butir berkontribusi setara.

# %%
X = StandardScaler().fit_transform(data[LIKERT])
def stabilitas(k, B=100, seed=SEED):
    base = KMeans(k, n_init=50, random_state=SEED).fit(X); rng = np.random.default_rng(seed); a = []
    for b in range(B):
        idx = rng.integers(0, len(X), len(X)); kb = KMeans(k, n_init=10, random_state=b).fit(X[idx])
        a.append(adjusted_rand_score(base.labels_, kb.predict(X)))
    return float(np.mean(a))
rows = []
for k in range(2, 8):
    km_ = KMeans(k, n_init=50, random_state=SEED).fit(X)
    rows.append({"k": k, "WCSS": round(km_.inertia_, 1), "Silhouette": round(silhouette_score(X, km_.labels_), 3),
                 "Davies-Bouldin": round(davies_bouldin_score(X, km_.labels_), 3),
                 "Calinski-Harabasz": round(calinski_harabasz_score(X, km_.labels_), 1),
                 "Stabilitas (ARI)": round(stabilitas(k), 3), "Klaster terkecil": int(np.bincount(km_.labels_).min()),
                 "Ukuran klaster": [int(x) for x in sorted(np.bincount(km_.labels_), reverse=True)]})
evk = pd.DataFrame(rows); evk.to_csv(RES / "evaluasi_k.csv", index=False); display(evk)

fig, ax = plt.subplots(1, 5, figsize=(17, 3.3))
for a_, (col, ttl, best) in zip(ax, [("WCSS", "Elbow (WCSS)", None), ("Silhouette", "Silhouette ↑", "max"), ("Davies-Bouldin", "Davies–Bouldin ↓", "min"),
                                      ("Calinski-Harabasz", "Calinski–Harabasz ↑", "max"), ("Stabilitas (ARI)", "Bootstrap stability (ARI) ↑", "max")]):
    a_.plot(evk["k"], evk[col], "o-", color=C_HIGH); a_.set_title(ttl, fontsize=10); a_.set_xlabel("k")
    if best: j = evk[col].idxmax() if best == "max" else evk[col].idxmin(); a_.plot(evk["k"][j], evk[col][j], "o", ms=11, mfc="none", mec=C_LOW, mew=2)
ax[4].axhline(.75, color=C_GREY, ls="--", lw=1); ax[4].text(7, .77, "stability threshold 0.75", ha="right", fontsize=7, color=C_GREY)
plt.tight_layout(); savefig("fig04_penentuan_k.png")

kandidat = evk[evk["Stabilitas (ARI)"] >= .75]
K = int(kandidat.loc[kandidat["Silhouette"].idxmax(), "k"])
print(f"k terpilih = {K} (silhouette tertinggi di antara k yang stabil, ARI >= 0,75)")
print(f"Silhouette = {evk.set_index('k').loc[K, 'Silhouette']:.3f}. Acuan Kaufman & Rousseeuw: 0,26–0,50 = struktur lemah-wajar, < 0,25 = tidak substansial.")

# %% [markdown]
# ### 6.1 Uji ketahanan (robustness) segmentasi
# Apakah segmen bergantung pada algoritma atau pilihan fitur? Dibandingkan dengan *Ward hierarchical* dan *Gaussian Mixture* (algoritma lain), serta K-Means dengan fitur berbeda (13 butir termasuk Q17; 12 butir + 6 skor skenario).

# %%
km = KMeans(K, n_init=50, random_state=SEED).fit(X); ref = km.labels_
def kfit(Xm): return KMeans(K, n_init=50, random_state=SEED).fit_predict(StandardScaler().fit_transform(Xm))
rob = pd.DataFrame([
 {"Pembanding": "Ward hierarchical (fitur sama)", "ARI vs K-Means utama": adjusted_rand_score(ref, AgglomerativeClustering(K, linkage="ward").fit_predict(X))},
 {"Pembanding": "Gaussian Mixture (fitur sama)", "ARI vs K-Means utama": adjusted_rand_score(ref, GaussianMixture(K, n_init=5, random_state=SEED).fit_predict(X))},
 {"Pembanding": "K-Means, 13 butir (termasuk Q17)", "ARI vs K-Means utama": adjusted_rand_score(ref, kfit(L[LIKERT_ALL]))},
 {"Pembanding": "K-Means, butir valid + 6 skor skenario", "ARI vs K-Means utama": adjusted_rand_score(ref, kfit(pd.concat([L[LIKERT], S[SKEN]], axis=1)))},
 {"Pembanding": "K-Means, seed berbeda (n_init=50, seed=7)", "ARI vs K-Means utama": adjusted_rand_score(ref, KMeans(K, n_init=50, random_state=7).fit_predict(X))},
 {"Pembanding": f"K-Means tanpa {int(straight.sum())} responden straight-lining (n={int((~straight).sum())})",
  "ARI vs K-Means utama": adjusted_rand_score(ref[~straight.values], kfit(L.loc[~straight, LIKERT]))},
]).round(3)
rob.to_csv(RES / "robustness_klaster.csv", index=False); display(rob)

# %% [markdown]
# ## 7. K-Means final dan profil segmen
# Segmen diberi nama berdasarkan rerata total skor kebiasaan (urut dari rendah ke tinggi). Perbedaan tiap butir diuji dengan **Mann–Whitney U** (data ordinal) + koreksi **Holm** dan ukuran efek *rank-biserial*.

# %%
data["Klaster"] = ref
urut = data.groupby("Klaster")["Total_Kebiasaan"].mean().sort_values().index.tolist()
NAMA = ["Ketahanan Sedang", "Ketahanan Tinggi"] if K == 2 else [f"Segmen {i+1}" for i in range(K)]
data["Segmen"] = data["Klaster"].map({kl: NAMA[i] for i, kl in enumerate(urut)})
SEG_ORDER = NAMA

ringkas = data.groupby("Segmen").agg(Jumlah=("ID", "count"), Rerata_Total_Kebiasaan=("Total_Kebiasaan", "mean"), SD=("Total_Kebiasaan", "std"),
                                     Rerata_Skor_Skenario=("Total_Skenario", "mean")).round(2).reindex(SEG_ORDER)
ringkas["Persen (%)"] = (ringkas["Jumlah"] / len(data) * 100).round(1); ringkas.to_csv(RES / "ringkasan_klaster.csv"); display(ringkas)

lo, hi = SEG_ORDER[0], SEG_ORDER[-1]
rows = []
for c in LIKERT:
    a_, b_ = data.loc[data.Segmen == lo, c], data.loc[data.Segmen == hi, c]
    U, p = stats.mannwhitneyu(a_, b_, alternative="two-sided"); rb = 1 - 2 * U / (len(a_) * len(b_))
    rows.append({"Butir": c, f"Rerata {lo}": a_.mean(), f"Rerata {hi}": b_.mean(), "Selisih": b_.mean() - a_.mean(), "Rank-biserial r": -rb, "p": p})
pb = pd.DataFrame(rows)
order = np.argsort(pb["p"].values); m_ = len(pb); holm = np.empty(m_); run = 0
for i, j in enumerate(order): run = max(run, min(1, (m_ - i) * pb["p"].values[j])); holm[j] = run
pb["p (Holm)"] = holm; pb = pb.round(4).sort_values("Selisih", ascending=False); pb.to_csv(RES / "profil_butir_per_segmen.csv", index=False); display(pb)
print("Butir yang paling membedakan segmen:", pb.head(3)["Butir"].tolist())

# %%
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1.1, 1.1, 1]})
# (a) PCA
pca = PCA(2, random_state=SEED).fit(X); pc = pca.transform(X)
for s in SEG_ORDER:
    m = (data.Segmen == s).values; ax[0].scatter(pc[m, 0], pc[m, 1], s=28, alpha=.7, c=SEG_COL.get(s, C_GREY), label=f"{tr(s)} (n={m.sum()})", edgecolor="white", lw=.4)
cen = pca.transform(km.cluster_centers_); ax[0].scatter(cen[:, 0], cen[:, 1], marker="X", s=160, c="k", label="Centroid")
ax[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)"); ax[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
ax[0].set_title("(a) Segment distribution (PCA)"); ax[0].legend(fontsize=8)
# (b) silhouette per sampel
sv = silhouette_samples(X, ref); y0 = 0
for kl in [urut[i] for i in range(K)]:
    v = np.sort(sv[ref == kl]); ax[1].fill_betweenx(np.arange(y0, y0 + len(v)), 0, v, color=SEG_COL.get(NAMA[urut.index(kl)], C_GREY), alpha=.85); y0 += len(v) + 5
ax[1].axvline(sv.mean(), color="k", ls="--", lw=1); ax[1].set_xlabel("Silhouette coefficient"); ax[1].set_yticks([]); ax[1].set_title(f"(b) Silhouette per respondent (mean {sv.mean():.3f})")
# (c) profil butir
x = np.arange(len(LIKERT)); w = .38
for i, s in enumerate(SEG_ORDER):
    ax[2].barh(x + (i - .5) * w, data.loc[data.Segmen == s, LIKERT].mean().values, height=w, color=SEG_COL.get(s, C_GREY), label=tr(s))
ax[2].set_yticks(x); ax[2].set_yticklabels(LIKERT); ax[2].invert_yaxis(); ax[2].set_xlim(1, 5); ax[2].set_xlabel("Mean score (1–5, higher = safer)")
ax[2].set_title("(c) Item profile per segment"); ax[2].legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, frameon=False)
plt.tight_layout(); savefig("fig05_segmen_kmeans.png")
print("Persen responden dengan silhouette negatif (kemungkinan salah klaster):", f"{(sv < 0).mean()*100:.1f}%"); KEY.update(silhouette_final=float(sv.mean()), silhouette_negatif_n=int((sv < 0).sum()), pca_pc1=float(pca.explained_variance_ratio_[0]), pca_pc2=float(pca.explained_variance_ratio_[1]))

# %% [markdown]
# ## 8. Hubungan segmen dengan karakteristik responden dan skor skenario
# Uji chi-square memerlukan frekuensi harapan ≥ 5 pada ≥ 80 % sel. Bila syarat itu **tidak** terpenuhi, dipakai **uji permutasi Monte-Carlo** (10.000 permutasi) — lebih tepat daripada chi-square asimtotik. Ditampilkan juga **Cramér's V** (ukuran efek) dan **p terkoreksi Holm** karena menguji beberapa variabel sekaligus. Usia digabung menjadi tiga kelompok agar sel tidak terlalu jarang.

# %%
def cramers_v(ct):
    chi2 = stats.chi2_contingency(ct, correction=False)[0]; n_ = ct.values.sum(); return float(np.sqrt(chi2 / (n_ * (min(ct.shape) - 1))))
def mc_chi2(ct, B=10000, seed=SEED):
    rng = np.random.default_rng(seed); obs = stats.chi2_contingency(ct, correction=False)[0]
    r = np.repeat(np.arange(ct.shape[0]), ct.sum(axis=1).values); cl = np.repeat(np.arange(ct.shape[1]), ct.sum(axis=0).values); cnt = 0
    for _ in range(B):
        t = np.zeros(ct.shape); np.add.at(t, (r, rng.permutation(cl)), 1)
        t = t[t.sum(1) > 0][:, t.sum(0) > 0]; cnt += stats.chi2_contingency(t, correction=False)[0] >= obs - 1e-9
    return (cnt + 1) / (B + 1)
data["Usia_grup"] = data["Q2"].map({"18-24 tahun": "18-24", "25-34 tahun": "25-34"}).fillna("35+")
data["Pendidikan_grup"] = df["Q4"].map(Q4_GRUP).values; data["Pekerjaan_grup"] = nom_df["Q5"].values
data["Frekuensi_transaksi"] = pd.Categorical(data["Q8"], ORD["Q8"], ordered=True)
fitur = {"Usia_grup": "Usia", "Q3": "Jenis kelamin", "Pendidikan_grup": "Pendidikan", "Pekerjaan_grup": "Pekerjaan", "Q8": "Frekuensi transaksi online", "Q10": "Pengalaman penipuan"}
rows = []
for q, nm in fitur.items():
    ct = pd.crosstab(data[q], data["Segmen"]).reindex(columns=SEG_ORDER); exp = stats.chi2_contingency(ct, correction=False)[3]
    pct_low = (exp < 5).mean() * 100; chi2, p_chi, dof, _ = stats.chi2_contingency(ct, correction=False)
    if pct_low > 20: p, metode = mc_chi2(ct), "Permutasi Monte-Carlo"
    else: p, metode = p_chi, "Chi-square"
    rows.append({"Variabel": nm, "χ²": round(chi2, 2), "dof": dof, "Sel harapan <5 (%)": round(pct_low), "Metode": metode, "p": p, "Cramér's V": round(cramers_v(ct), 3)})
    ct.to_csv(RES / f"crosstab_{q}.csv")
chi = pd.DataFrame(rows); o = np.argsort(chi["p"].values); run = 0; h = np.empty(len(chi))
for i, j in enumerate(o): run = max(run, min(1, (len(chi) - i) * chi["p"].values[j])); h[j] = run
chi["p (Holm)"] = h.round(4); chi["p"] = chi["p"].round(4); chi["Signifikan (Holm<0,05)"] = np.where(chi["p (Holm)"] < .05, "Ya", "Tidak")
chi.to_csv(RES / "uji_hubungan_segmen.csv", index=False); display(chi)
print(pd.crosstab(data["Usia_grup"], data["Segmen"], normalize="index").mul(100).round(1).to_string())

# %%
ct_lab = pd.crosstab(data["Segmen"], data["Label"]).reindex(index=SEG_ORDER, columns=["Rendah", "Sedang", "Tinggi"]); ct_lab.to_csv(RES / "segmen_vs_label_skenario.csv"); display(ct_lab)
rho, p_rho = stats.spearmanr(data["Total_Kebiasaan"], data["Total_Skenario"])
U, p_u = stats.mannwhitneyu(data.loc[data.Segmen == lo, "Total_Skenario"], data.loc[data.Segmen == hi, "Total_Skenario"])
print(f"Spearman skor kebiasaan (self-report) vs skor skenario (perilaku): rho = {rho:.3f}, p = {p_rho:.4g}")
print(f"Mann-Whitney skor skenario antar-segmen: U = {U:.0f}, p = {p_u:.4g}")
KEY.update(spearman_rho=float(rho), spearman_p=float(p_rho), mw_skenario_U=float(U), mw_skenario_p=float(p_u))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
pc_ = pd.crosstab(data["Segmen"], data["Label"], normalize="index").reindex(index=SEG_ORDER, columns=["Rendah", "Sedang", "Tinggi"]) * 100
pc_.index = [tr(i) for i in pc_.index]; pc_.columns = [tr(c) for c in pc_.columns]
pc_.plot(kind="bar", stacked=True, ax=ax[0], color=[C_LOW, C_GREY, C_HIGH], edgecolor="white", rot=0); ax[0].set_ylabel("% of respondents"); ax[0].set_xlabel(""); ax[0].set_title("K-Means segment vs scenario label"); ax[0].legend(title="Scenario label", fontsize=8)
ax[1].scatter(data["Total_Kebiasaan"] + np.random.default_rng(1).uniform(-.25, .25, len(data)), data["Total_Skenario"] + np.random.default_rng(2).uniform(-.15, .15, len(data)),
              c=data["Segmen"].map(SEG_COL), s=22, alpha=.7, edgecolor="white", lw=.3)
ax[1].set_xlabel("Total habit score (self-report)"); ax[1].set_ylabel("Total scenario score (behaviour)"); ax[1].set_title(f"Self-report vs scenarios (ρ = {rho:.2f})")
plt.tight_layout(); savefig("fig06_segmen_vs_skenario.png")
