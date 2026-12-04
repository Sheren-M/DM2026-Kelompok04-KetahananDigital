"""Membuat gambar naskah (ukuran satu kolom JoDENS, ±8,5 cm) dari data dan hasil analisis.

Seluruh angka dibaca dari dataset/processed/ dan results/ (keluaran notebook), atau dihitung ulang
dari data yang sama dengan seed yang sama. Tidak ada angka yang diketik manual.
Jalankan setelah notebook:  python make_manuscript_figures.py   (dari folder code/)
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from c45 import C45Classifier  # noqa: E402

RES, FIG, PROC = ROOT / "results", ROOT / "figures", ROOT / "dataset/processed"
C_LOW, C_HIGH, C_GREY = "#E69F00", "#0072B2", "#6B7280"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
W = 3.35  # inci (≈ 8,5 cm)

data = pd.read_csv(PROC / "data_dengan_segmen.csv")
LIK = [c for c in ["Q12", "Q13", "Q14", "Q15", "Q16", "Q18", "Q19", "Q20", "Q21", "Q22", "Q23", "Q24"]]
SEG = {"Ketahanan Sedang": C_LOW, "Ketahanan Tinggi": C_HIGH}


def fig_alur():
    steps = ["Kuesioner Google Form\n(161 respons)", "Audit & pembersihan data\n(filter Batam → 160 valid)",
             "Skoring Likert & skenario,\nvalidasi & reliabilitas (12 butir)", "K-Means: pemilihan k\n(5 indeks + stabilitas bootstrap)",
             "Profil segmen & uji hubungan\n(Mann-Whitney, χ²/permutasi, Holm)", "C4.5 (gain ratio, pruning)\nnested CV + baseline + uji signifikansi",
             "Interpretasi hasil\n& kesimpulan"]
    fig, ax = plt.subplots(figsize=(W, 3.0)); ax.set_xlim(0, 1); ax.set_ylim(-.02, 1.02); ax.axis("off")
    n = len(steps); h = .105; gap = (1 - n * h) / (n - 1)
    for i, s in enumerate(steps):
        y = 1 - (i + 1) * h - i * gap
        ax.add_patch(FancyBboxPatch((.08, y), .84, h, boxstyle="round,pad=0.005,rounding_size=0.015", fc="#EAF2F8" if i not in (3, 5) else "#FFF3D6", ec="k", lw=.6))
        ax.text(.5, y + h / 2, s, ha="center", va="center", fontsize=6.6)
        if i < n - 1: ax.annotate("", xy=(.5, y - gap + .004), xytext=(.5, y - .004), arrowprops=dict(arrowstyle="-|>", lw=.7, color="k"))
    fig.savefig(FIG / "ms_fig1_alur_penelitian.png"); plt.close(fig)


def fig_k():
    e = pd.read_csv(RES / "evaluasi_k.csv"); fig, ax = plt.subplots(2, 2, figsize=(W, 2.7))
    spec = [("Silhouette", "Silhouette (↑)"), ("Davies-Bouldin", "Davies–Bouldin (↓)"), ("Calinski-Harabasz", "Calinski–Harabasz (↑)"), ("Stabilitas (ARI)", "Stabilitas bootstrap, ARI (↑)")]
    for a, (c, t) in zip(ax.ravel(), spec):
        a.plot(e["k"], e[c], "o-", color=C_HIGH, ms=3, lw=1); a.set_title(t); a.set_xticks(e["k"])
        j = e[c].idxmin() if c == "Davies-Bouldin" else e[c].idxmax(); a.plot(e["k"][j], e[c][j], "o", ms=8, mfc="none", mec=C_LOW, mew=1.2)
        if c == "Stabilitas (ARI)": a.axhline(.75, color=C_GREY, ls="--", lw=.7); a.text(7, .77, "batas 0.75", ha="right", fontsize=5.8, color=C_GREY)
        a.set_xlabel("k")
    plt.tight_layout(h_pad=.8, w_pad=.8); fig.savefig(FIG / "ms_fig2_penentuan_k.png"); plt.close(fig)


def fig_pca():
    X = StandardScaler().fit_transform(data[LIK]); km = KMeans(2, n_init=50, random_state=42).fit(X)
    # pastikan label konsisten dengan data_dengan_segmen.csv (ARI = 1)
    from sklearn.metrics import adjusted_rand_score
    assert adjusted_rand_score(km.labels_, data["Klaster"]) == 1.0
    pca = PCA(2, random_state=42).fit(X); pc = pca.transform(X); cen = pca.transform(km.cluster_centers_)
    fig, ax = plt.subplots(figsize=(W, 2.5))
    for s, c in SEG.items():
        m = (data["Segmen"] == s).values; ax.scatter(pc[m, 0], pc[m, 1], s=9, alpha=.75, color=c, edgecolor="white", lw=.3, label=f"{s} (n = {m.sum()})")
    ax.scatter(cen[:, 0], cen[:, 1], marker="X", s=45, c="k", label="Centroid")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% varians)"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% varians)")
    ax.legend(loc="lower left", frameon=False); fig.savefig(FIG / "ms_fig3_pca_segmen.png"); plt.close(fig)


def fig_profil():
    pb = pd.read_csv(RES / "profil_butir_per_segmen.csv").set_index("Butir").loc[LIK]
    fig, ax = plt.subplots(figsize=(W, 2.7)); y = np.arange(len(LIK)); h = .38
    ax.barh(y - h / 2, pb["Rerata Ketahanan Sedang"], h, color=C_LOW, label="Ketahanan Sedang"); ax.barh(y + h / 2, pb["Rerata Ketahanan Tinggi"], h, color=C_HIGH, label="Ketahanan Tinggi")
    ax.set_yticks(y); ax.set_yticklabels(LIK); ax.invert_yaxis(); ax.set_xlim(1, 5); ax.set_xlabel("Rerata skor butir (1–5; makin tinggi makin aman)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, frameon=False); fig.savefig(FIG / "ms_fig4_profil_butir.png"); plt.close(fig)


def fig_model():
    h = pd.read_csv(RES / "hasil_evaluasi_nested_cv.csv"); tasks = [("A", "Model A: profil → segmen"), ("B", "Model B: → label skenario (3 kelas)"), ("B2", "Model B2: → label skenario biner"), ("C", "Model C: butir Likert → segmen")]
    order = ["Majority class", "Acak (proporsi kelas)", "CART (entropy, tuned)", "C4.5 (tuned)", "Random Forest (acuan)", "Regresi Logistik (acuan)"]
    lab = ["Majority", "Acak", "CART", "C4.5", "Rand. Forest", "Reg. Logistik"]
    fig, ax = plt.subplots(2, 2, figsize=(W, 3.5), sharex=True)
    for a, (k, t) in zip(ax.ravel(), tasks):
        d = h[h.Tugas == k].set_index("Model").loc[order]; cols = [C_HIGH if m == "C4.5 (tuned)" else ("#B8BEC7" if "acuan" in m else C_GREY) for m in order]
        a.barh(range(6), d["Balanced_Acc"], xerr=d["Balanced_Acc_sd"], color=cols, ecolor="k", error_kw=dict(lw=.5, capsize=1))
        a.set_yticks(range(6)); a.set_yticklabels(lab, fontsize=6); a.invert_yaxis(); a.set_title(t, fontsize=6.6); a.set_xlim(.2, 1.12); a.set_xticks([.25, .5, .75, 1.0]); a.set_xticklabels(["0.25", "0.50", "0.75", "1.00"])
        for i, v in enumerate(d["Balanced_Acc"]): a.text(v + d["Balanced_Acc_sd"].iloc[i] + .015, i, f"{v:.2f}", va="center", fontsize=5.6)
    for a in ax[1]: a.set_xlabel("Balanced accuracy (rerata ± SD)")
    plt.tight_layout(h_pad=.8, w_pad=.6); fig.savefig(FIG / "ms_fig5_perbandingan_model.png"); plt.close(fig)


def fig_pohon():
    X = data[LIK].reset_index(drop=True); y = data["Segmen"]
    m = C45Classifier(max_depth=4, min_samples_leaf=5, cf=None).fit(X, y)       # hiperparameter terpilih Model C (results/uji_permutasi_c45.csv)
    chk = pd.read_csv(RES / "aturan_c45_model_C.csv")
    assert m.rules()["Aturan"].tolist() == chk["Aturan"].tolist() and m.rules()["n"].tolist() == chk["n"].tolist(), "pohon tidak sama dengan hasil notebook"
    # tata letak kiri→kanan: x = kedalaman, y = urutan daun
    pos, cnt = {}, [0]

    def lay(n, d):
        if n.is_leaf: yy = cnt[0]; cnt[0] += 1
        else: yy = float(np.mean([lay(c, d + 1) for c in n.children.values()]))
        pos[id(n)] = (d, yy); return yy
    lay(m.tree_, 0); nl = cnt[0]
    fig, ax = plt.subplots(figsize=(W, 3.6)); ax.axis("off"); ax.set_xlim(-.45, m.depth() + .85); ax.set_ylim(nl - .4, -.6)

    def draw(n):
        x, yy = pos[id(n)]
        if n.is_leaf:
            cls = m.classes_[int(n.counts.argmax())]; ax.text(x, yy, f"{'Sedang' if 'Sedang' in cls else 'Tinggi'}\n{int(n.counts.max())}/{n.n}", ha="center", va="center", fontsize=5.6,
                                                              bbox=dict(boxstyle="round,pad=0.25", fc=SEG[cls], ec="k", lw=.4, alpha=.6)); return
        ax.text(x, yy, f"{n.feature} ≤ {int(np.floor(n.threshold))}?", ha="center", va="center", fontsize=5.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="k", lw=.5))
        for lab, ch in zip(["ya", "tidak"], n.children.values()):
            cx, cy = pos[id(ch)]; ax.plot([x + .2, cx - .2], [yy, cy], color="k", lw=.5, zorder=0); ax.text(x + .5 * (cx - x), yy + .5 * (cy - yy), lab, fontsize=5.2, ha="center", va="center", color=C_GREY, bbox=dict(fc="white", ec="none", pad=.4)); draw(ch)
    draw(m.tree_); fig.savefig(FIG / "ms_fig6_pohon_c45_model_C.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_alur, fig_k, fig_pca, fig_profil, fig_model, fig_pohon): f(); print("ok", f.__name__)
