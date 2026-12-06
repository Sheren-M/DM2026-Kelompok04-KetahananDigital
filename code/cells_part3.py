# %% [markdown]
# ## 9. Klasifikasi dengan C4.5
# **Perbaikan utama:** `DecisionTreeClassifier(criterion="entropy")` pada scikit-learn sebenarnya adalah **CART**, bukan C4.5 (tidak memakai *gain ratio*, selalu biner, tidak ada pruning berbasis kesalahan). Agar klaim "C4.5" pada artikel benar, di bawah ini diimplementasikan **C4.5 asli** (kelas `C45Classifier`, juga tersedia di `code/c45.py`):
# *gain ratio* + heuristik rerata-gain Quinlan, *multiway split* untuk atribut kategorikal, ambang biner untuk atribut numerik/ordinal, dan *pessimistic error pruning* (confidence factor).
# Pohon CART-entropy tetap dipakai sebagai **model pembanding**.

# %%
# C45SOURCE
# %% [markdown]
# ### 9.1 Rancangan eksperimen
# | Model | Target | Fitur | Tujuan |
# |---|---|---|---|
# | **A** | Segmen K-Means | profil & pengalaman digital (Q2–Q11) | Apakah *siapa* responden dapat memprediksi segmennya? |
# | **B** | Label skenario (3 kelas) | profil + butir Likert valid | Apakah profil & kebiasaan memprediksi keputusan nyata di skenario? |
# | **B2** | Label biner (Aman penuh / Ada kerentanan) | idem | *Sensitivity analysis* untuk B |
# | **C** | Segmen K-Means | butir Likert valid | **Model penjelas (surrogate)**: aturan IF-THEN yang mendeskripsikan tiap segmen. Akurasinya tinggi *by construction* (segmen dibentuk dari butir yang sama) sehingga dilaporkan sebagai *fidelity*, bukan kemampuan generalisasi |
#
# **Evaluasi:** *nested cross-validation* — lingkar luar = 5-fold stratified × 10 pengulangan (estimasi kinerja), lingkar dalam = 3-fold untuk *tuning* hiperparameter (kedalaman, minimum data per daun, confidence factor). Dengan ini hiperparameter **tidak** dipilih memakai data uji (versi awal memakai nilai tetap tanpa justifikasi).
# **Metrik:** akurasi, *balanced accuracy*, macro-F1, MCC, dan AUC (OvR) — akurasi saja menyesatkan pada kelas tidak seimbang. **Pembanding:** *majority-class*, tebakan acak sesuai proporsi, CART, Random Forest dan Regresi Logistik (batas atas informasi yang tersedia pada fitur).
# **Uji signifikansi:** uji permutasi label (200 permutasi) terhadap *balanced accuracy* C4.5.

# %%
X_prof = pd.concat([ord_df, nom_df], axis=1)                       # ordinal numerik + nominal kategorikal
X_lik = data[LIKERT].reset_index(drop=True)
X_full = pd.concat([X_prof, X_lik], axis=1)
def enc(Xm): return pd.get_dummies(Xm, dtype=int)                  # untuk model sklearn (CART/RF/LR)
TASKS = {
 "A": dict(nama="Model A: profil → segmen", X=X_prof, y=data["Segmen"]),
 "B": dict(nama="Model B: profil+kebiasaan → label skenario (3 kelas)", X=X_full, y=data["Label"]),
 "B2": dict(nama="Model B2: profil+kebiasaan → label biner", X=X_full, y=data["Label_Biner"]),
 "C": dict(nama="Model C: butir Likert → segmen (penjelas)", X=X_lik, y=data["Segmen"]),
}
for k_, t in TASKS.items(): print(f"{k_}: fitur={t['X'].shape[1]:>2} | " + ", ".join(f"{a}={b}" for a, b in t['y'].value_counts().items()) + f" | baseline mayoritas = {t['y'].value_counts(normalize=True).max():.3f}")

GRID_C45 = {"max_depth": [2, 3, 4], "min_samples_leaf": [5, 10, 15], "cf": [None, 0.25]}
GRID_CART = {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [5, 10, 15]}
N_REP = 10

def metrics(y, p, proba, classes):
    m = dict(Akurasi=accuracy_score(y, p), Balanced_Acc=balanced_accuracy_score(y, p), Macro_F1=f1_score(y, p, average="macro"), MCC=matthews_corrcoef(y, p))
    try:
        m["AUC"] = roc_auc_score(y, proba[:, 1]) if len(classes) == 2 else roc_auc_score(y, proba, multi_class="ovr", labels=classes, average="macro")
    except Exception: m["AUC"] = np.nan
    return m

def nested_eval(est, X, y, grid=None, encode=False, n_rep=N_REP, seed=SEED):
    Xm = enc(X) if encode else X; y = pd.Series(y).reset_index(drop=True); classes = np.sort(y.unique())
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=seed); rec = []; pooled = {}
    for i, (tr, te) in enumerate(outer.split(Xm, y)):
        m = clone(est)
        if grid: m = GridSearchCV(m, grid, cv=StratifiedKFold(3, shuffle=True, random_state=seed + i), scoring="balanced_accuracy", n_jobs=1)
        m.fit(Xm.iloc[tr], y.iloc[tr]); p = m.predict(Xm.iloc[te])
        pr = m.predict_proba(Xm.iloc[te]) if hasattr(m, "predict_proba") else None
        rec.append(metrics(y.iloc[te], p, pr, classes))
        if i // 5 == 0: pooled.update(dict(zip(te, p)))               # prediksi gabungan pengulangan pertama (untuk confusion matrix)
    r = pd.DataFrame(rec); out = {f"{c}": r[c].mean() for c in r}; out.update({f"{c}_sd": r[c].std() for c in r})
    return out, pd.Series(pooled).sort_index(), r

MODELS = {
 "Majority class": (DummyClassifier(strategy="most_frequent"), None, False),
 "Acak (proporsi kelas)": (DummyClassifier(strategy="stratified", random_state=SEED), None, False),
 "CART (entropy, tuned)": (DecisionTreeClassifier(criterion="entropy", random_state=SEED), GRID_CART, True),
 "C4.5 (tuned)": (C45Classifier(), GRID_C45, False),
 "Random Forest (acuan)": (RandomForestClassifier(300, min_samples_leaf=3, random_state=SEED, n_jobs=1), None, True),
 "Regresi Logistik (acuan)": (__import__("sklearn.pipeline", fromlist=["make_pipeline"]).make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=.5)), None, True),
}
HASIL, PRED_C45, FOLDS = [], {}, {}
import time; t0 = time.time()
for k_, t in TASKS.items():
    for nm, (est, grid, e) in MODELS.items():
        r, pooled, perfold = nested_eval(est, t["X"], t["y"], grid, e); FOLDS[(k_, nm)] = perfold
        HASIL.append({"Tugas": k_, "Model": nm, **r})
        if nm == "C4.5 (tuned)": PRED_C45[k_] = pooled
    print(f"Tugas {k_} selesai ({time.time()-t0:.0f} dtk)")
hasil = pd.DataFrame(HASIL)
cols = ["Tugas", "Model", "Akurasi", "Akurasi_sd", "Balanced_Acc", "Balanced_Acc_sd", "Macro_F1", "MCC", "AUC"]
hasil[cols].round(3).to_csv(RES / "hasil_evaluasi_nested_cv.csv", index=False)
for k_ in TASKS: print(f"\n=== {TASKS[k_]['nama']} ==="); print(hasil[hasil.Tugas == k_][cols[1:]].round(3).to_string(index=False))

# %% [markdown]
# ### 9.2 Signifikansi
# **(a) Uji-t resampling terkoreksi Nadeau–Bengio** (pada 50 lipatan *nested CV*): apakah *balanced accuracy* C4.5 lebih tinggi daripada *majority class*? Koreksi diperlukan karena lipatan CV berulang saling bergantung (uji-t biasa terlalu optimistis). Ini uji utama.
# **(b) Uji permutasi label** (200 permutasi; *p* minimum = 1/201 ≈ 0,005). Hiperparameter di sini dipilih dengan `GridSearchCV` pada seluruh data, sehingga hasilnya **sedikit optimistis** dan hanya dipakai sebagai pelengkap.

# %%
def nadeau_bengio(a, b, n_test_over_train=0.25):
    d = np.asarray(a) - np.asarray(b); J = len(d); v = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / J + n_test_over_train) * v) if v > 0 else np.inf
    return t, 1 - stats.t.cdf(t, J - 1)
nb_rows = []
for k_ in TASKS:
    d_ = FOLDS[(k_, "C4.5 (tuned)")]["Balanced_Acc"].values - FOLDS[(k_, "Majority class")]["Balanced_Acc"].values
    t_, p_ = nadeau_bengio(FOLDS[(k_, "C4.5 (tuned)")]["Balanced_Acc"], FOLDS[(k_, "Majority class")]["Balanced_Acc"])
    nb_rows.append({"Tugas": k_, "Selisih balanced acc (C4.5 - majority)": round(d_.mean(), 3), "t": round(t_, 2), "p (satu sisi, Nadeau-Bengio)": round(p_, 4),
                    "C4.5 > baseline (p<0,05)": "Ya" if p_ < .05 else "Tidak"})
nbt = pd.DataFrame(nb_rows)
# koreksi Holm atas keempat uji (A, B, B2, C) agar kesimpulan tidak bergantung pada perbandingan ganda
_p = nbt["p (satu sisi, Nadeau-Bengio)"].values; _o = np.argsort(_p); _h = np.empty(len(_p)); _run = 0.0
for _i, _j in enumerate(_o): _run = max(_run, min(1.0, (len(_p) - _i) * _p[_j])); _h[_j] = _run
nbt["p (Holm, 4 uji)"] = _h.round(4); nbt["C4.5 > baseline setelah Holm (p<0,05)"] = np.where(_h < .05, "Ya", "Tidak")
nbt.to_csv(RES / "uji_nadeau_bengio_vs_baseline.csv", index=False); display(nbt)

# %% [markdown]
# **(b) Uji permutasi**

# %%
FINAL, perm_rows = {}, []
for k_, t in TASKS.items():
    gs = GridSearchCV(C45Classifier(), GRID_C45, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="balanced_accuracy").fit(t["X"], t["y"])
    FINAL[k_] = gs.best_estimator_
    sc, _, p = permutation_test_score(clone(gs.best_estimator_), t["X"], t["y"], cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                      scoring="balanced_accuracy", n_permutations=200, random_state=SEED)
    perm_rows.append({"Tugas": k_, "Hiperparameter terpilih": gs.best_params_, "Balanced acc (CV)": round(sc, 3), "p permutasi": round(p, 4),
                      "Signifikan (p<0,05)": "Ya" if p < .05 else "Tidak"})
perm = pd.DataFrame(perm_rows); perm.to_csv(RES / "uji_permutasi_c45.csv", index=False); display(perm)

# %% [markdown]
# ### 9.3 Perbandingan visual kinerja dan matriks konfusi (nested CV, pengulangan pertama)

# %%
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
for a_, k_ in zip(ax, TASKS):
    h = hasil[hasil.Tugas == k_].set_index("Model")["Balanced_Acc"]; sd = hasil[hasil.Tugas == k_].set_index("Model")["Balanced_Acc_sd"]
    colors = [C_HIGH if m == "C4.5 (tuned)" else (C_GREY if "acuan" not in m else "#9CA3AF") for m in h.index]
    a_.barh(range(len(h)), h.values, xerr=sd.values, color=colors, ecolor="k", error_kw=dict(lw=.8)); a_.set_yticks(range(len(h))); a_.set_yticklabels([tr(i) for i in h.index], fontsize=8)
    a_.axvline(h["Majority class"], color=C_LOW, ls="--", lw=1); a_.invert_yaxis(); a_.set_title(f"Model {k_}", fontsize=10); a_.set_xlabel("Balanced accuracy"); a_.set_xlim(.3, 1.0)
    for i, v in enumerate(h.values): a_.text(min(v + sd.values[i] + .015, .96), i, f"{v:.2f}", va="center", fontsize=8)
plt.tight_layout(); savefig("fig07_perbandingan_model.png")

fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
for a_, k_ in zip(ax, TASKS):
    y = TASKS[k_]["y"].reset_index(drop=True); cls = sorted(y.unique()); p = PRED_C45[k_]
    ConfusionMatrixDisplay(confusion_matrix(y.loc[p.index], p, labels=cls), display_labels=[{"Ketahanan Sedang": "Moderate", "Ketahanan Tinggi": "High"}.get(c, tr(c))[:12] for c in cls]).plot(ax=a_, cmap="Blues", colorbar=False, values_format="d")
    a_.set_title(f"Model {k_}: accuracy {accuracy_score(y.loc[p.index], p):.2f}", fontsize=10); a_.tick_params(axis="x", rotation=20)
plt.tight_layout(); savefig("fig08_confusion_matrix_c45.png")

# %% [markdown]
# ### 9.4 Pohon keputusan, aturan IF-THEN, dan pentingnya atribut (model akhir C4.5)

# %%
FRIENDLY = {"A": "Model A (profile → segment)", "B": "Model B (→ scenario label)", "B2": "Model B2 (→ binary label)", "C": "Model C (segment descriptor)"}
for k_ in TASKS:
    m = FINAL[k_]; nL = m.n_leaves()
    fig, ax = plt.subplots(figsize=(max(7, 2.0 * nL), 2.2 + 1.5 * max(m.depth(), 1)))
    m.plot(ax, tr=tr); ax.set_title(f"C4.5 decision tree — {FRIENDLY[k_]}  |  params: {m.get_params()}", fontsize=9)
    savefig(f"fig09_pohon_c45_model_{k_}.png")
    r = m.rules(); r.to_csv(RES / f"aturan_c45_model_{k_}.csv", index=False); (RES / f"pohon_c45_model_{k_}.txt").write_text(m.export_text())
    imp = m.feature_importance(); imp[imp > 0].round(3).to_csv(RES / f"importance_c45_model_{k_}.csv", header=["Importance"])
    print(f"\n######## {FRIENDLY[k_]} — daun: {nL}, kedalaman: {m.depth()} ########"); print(m.export_text()); display(r); print("Atribut penting:", dict(imp[imp > 0].round(3)))

# %% [markdown]
# ## 10. Ringkasan akhir

# %%
c45 = hasil[hasil.Model == "C4.5 (tuned)"].set_index("Tugas"); maj = hasil[hasil.Model == "Majority class"].set_index("Tugas"); cart = hasil[hasil.Model.str.startswith("CART")].set_index("Tugas")
ring = pd.DataFrame({"Model": [TASKS[k]["nama"] for k in TASKS], "Akurasi C4.5": c45["Akurasi"].round(3).values, "± SD": c45["Akurasi_sd"].round(3).values,
                     "Balanced acc C4.5": c45["Balanced_Acc"].round(3).values, "Macro-F1": c45["Macro_F1"].round(3).values, "MCC": c45["MCC"].round(3).values,
                     "Akurasi baseline mayoritas": maj["Akurasi"].round(3).values, "Akurasi CART": cart["Akurasi"].round(3).values,
                     "p permutasi (optimistis)": perm["p permutasi"].values, "p Nadeau-Bengio": nbt["p (satu sisi, Nadeau-Bengio)"].values}, index=list(TASKS))
ring["Lebih baik dari baseline (balanced acc)?"] = nbt["C4.5 > baseline (p<0,05)"].values
ring.to_csv(RES / "ringkasan_model.csv"); display(ring)
pd.Series(KEY, name="nilai").to_csv(RES / "ringkasan_statistik.csv")
data.drop(columns=["Frekuensi_transaksi"]).to_csv(PROC / "data_dengan_segmen.csv", index=False)
print("File hasil di results/:", sorted(p.name for p in RES.glob("*"))[:60]); print("Gambar di figures/:", sorted(p.name for p in FIG.glob("*.png")))
