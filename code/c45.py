"""Implementasi C4.5 (Quinlan, 1993) yang kompatibel dengan scikit-learn.

Ciri khas C4.5 yang diimplementasikan (tidak tersedia di DecisionTreeClassifier sklearn,
yang sebenarnya CART):
  * Kriteria pemisahan GAIN RATIO (bukan sekadar information gain / gini).
  * Heuristik Quinlan: hanya atribut dengan information gain >= rata-rata gain
    kandidat yang dipertimbangkan untuk gain ratio.
  * Atribut kategorikal -> split multiway (satu cabang per nilai).
  * Atribut numerik/ordinal -> split biner dengan ambang (threshold) terbaik.
  * Pruning berbasis kesalahan (pessimistic error pruning) dengan confidence factor (cf).

Catatan: penanganan missing value tidak diimplementasikan karena data kuesioner
sudah lengkap (0 missing value).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin


def _entropy(counts):
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts[counts > 0] / n
    return float(-(p * np.log2(p)).sum())


def _upper_error(n, e, cf):
    """Batas atas kesalahan (pendekatan Wilson/normal) seperti pada pruning C4.5."""
    if n == 0:
        return 0.0
    z = norm.ppf(1 - cf)
    f = e / n
    num = f + z * z / (2 * n) + z * np.sqrt(f / n - f * f / n + z * z / (4 * n * n))
    return float(num / (1 + z * z / n) * n)


class _Node:
    __slots__ = ("counts", "feature", "kind", "threshold", "children", "values", "depth", "default")

    def __init__(self, counts, depth):
        self.counts = counts
        self.depth = depth
        self.feature = None
        self.kind = None          # 'num' | 'cat' | None (daun)
        self.threshold = None
        self.children = {}        # num: {'le':node,'gt':node}; cat: {nilai:node}
        self.values = None

    @property
    def is_leaf(self):
        return self.feature is None

    @property
    def n(self):
        return int(self.counts.sum())

    @property
    def errors(self):
        return int(self.counts.sum() - self.counts.max())


class C45Classifier(BaseEstimator, ClassifierMixin):
    """C4.5 decision tree.

    Parameters
    ----------
    max_depth : int | None
    min_samples_leaf : int          minimum data pada tiap cabang (setara -m pada C4.5)
    cf : float | None               confidence factor pruning (0.25 = default Quinlan). None = tanpa pruning.
    use_avg_gain_filter : bool      heuristik Quinlan (gain >= rata-rata gain)
    """

    def __init__(self, max_depth=4, min_samples_leaf=5, cf=0.25, use_avg_gain_filter=True):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.cf = cf
        self.use_avg_gain_filter = use_avg_gain_filter

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(y)
        self.classes_, yi = np.unique(y, return_inverse=True)
        self.feature_names_ = list(X.columns)
        self.is_cat_ = {c: not pd.api.types.is_numeric_dtype(X[c]) for c in X.columns}
        self.n_features_in_ = X.shape[1]
        self._X = X
        self._y = yi
        self.tree_ = self._grow(np.arange(len(X)), depth=0)
        if self.cf is not None:
            self._prune(self.tree_)
        del self._X, self._y
        return self

    def _counts(self, idx):
        return np.bincount(self._y[idx], minlength=len(self.classes_))

    def _grow(self, idx, depth):
        node = _Node(self._counts(idx), depth)
        if (len(idx) < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)
                or (node.counts > 0).sum() == 1):
            return node
        base = _entropy(node.counts)
        cands = []
        for c in self.feature_names_:
            r = self._best_split(idx, c, base)
            if r is not None:
                cands.append(r)
        if not cands:
            return node
        if self.use_avg_gain_filter:
            avg = np.mean([r["gain"] for r in cands])
            pool = [r for r in cands if r["gain"] >= avg - 1e-12]
        else:
            pool = cands
        best = max(pool, key=lambda r: r["gain_ratio"])
        if best["gain"] <= 1e-9:
            return node
        node.feature, node.kind = best["feature"], best["kind"]
        if best["kind"] == "num":
            node.threshold = best["threshold"]
            col = self._X[node.feature].to_numpy()
            node.children = {"le": self._grow(idx[col[idx] <= node.threshold], depth + 1),
                             "gt": self._grow(idx[col[idx] > node.threshold], depth + 1)}
        else:
            node.values = best["groups"]
            col = self._X[node.feature].to_numpy()
            node.children = {v: self._grow(idx[col[idx] == v], depth + 1) for v in best["groups"]}
        return node

    def _best_split(self, idx, c, base):
        col = self._X[c].to_numpy()[idx]
        yy = self._y[idx]
        n = len(idx)
        k = len(self.classes_)
        m = self.min_samples_leaf
        if self.is_cat_[c]:
            vals = np.unique(col)
            if len(vals) < 2:
                return None
            groups = [np.bincount(yy[col == v], minlength=k) for v in vals]
            sizes = np.array([g.sum() for g in groups])
            # nilai langka (< m) diperbolehkan, tetapi minimal dua cabang harus >= m
            if (sizes >= m).sum() < 2:
                return None
            cond = sum(s / n * _entropy(g) for s, g in zip(sizes, groups))
            split_info = _entropy(sizes)
            kind, extra = "cat", {"groups": list(vals)}
        else:
            order = np.argsort(col, kind="stable")
            cs, ys = col[order], yy[order]
            uniq = np.unique(cs)
            if len(uniq) < 2:
                return None
            left = np.zeros(k, dtype=int)
            total = np.bincount(ys, minlength=k)
            best_t, best_cond, best_sizes, pos = None, None, None, 0
            for u_i in range(len(uniq) - 1):
                t = uniq[u_i]
                while pos < n and cs[pos] <= t:
                    left[ys[pos]] += 1
                    pos += 1
                nl, nr = pos, n - pos
                if nl < m or nr < m:
                    continue
                right = total - left
                cond_t = nl / n * _entropy(left) + nr / n * _entropy(right)
                if best_cond is None or cond_t < best_cond - 1e-12:
                    best_t, best_cond, best_sizes = (t + uniq[u_i + 1]) / 2.0, cond_t, np.array([nl, nr])
            if best_t is None:
                return None
            cond, split_info = best_cond, _entropy(best_sizes)
            kind, extra = "num", {"threshold": float(best_t)}
        gain = base - cond
        if gain <= 1e-9 or split_info <= 1e-12:
            return None
        return {"feature": c, "kind": kind, "gain": gain, "gain_ratio": gain / split_info, **extra}

    # -------------------------------------------------------------- pruning
    def _subtree_est_errors(self, node):
        if node.is_leaf:
            return _upper_error(node.n, node.errors, self.cf)
        return sum(self._subtree_est_errors(ch) for ch in node.children.values())

    def _prune(self, node):
        if node.is_leaf:
            return
        for ch in node.children.values():
            self._prune(ch)
        leaf_err = _upper_error(node.n, node.errors, self.cf)
        if leaf_err <= self._subtree_est_errors(node) + 1e-9:
            node.feature = node.kind = node.threshold = node.values = None
            node.children = {}

    # -------------------------------------------------------------- predict
    def _leaf(self, row, node):
        while not node.is_leaf:
            v = row[node.feature]
            if node.kind == "num":
                node = node.children["le" if v <= node.threshold else "gt"]
            else:
                nxt = node.children.get(v)
                if nxt is None:      # nilai tak dikenal -> berhenti di node ini
                    return node
                node = nxt
        return node

    def predict_proba(self, X):
        X = pd.DataFrame(X).reset_index(drop=True)
        k = len(self.classes_)
        out = np.zeros((len(X), k))
        for i in range(len(X)):
            leaf = self._leaf(X.iloc[i], self.tree_)
            out[i] = (leaf.counts + 1.0) / (leaf.counts.sum() + k)   # Laplace
        return out

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    # ------------------------------------------------------------- reporting
    def n_leaves(self):
        def f(n):
            return 1 if n.is_leaf else sum(f(c) for c in n.children.values())
        return f(self.tree_)

    def depth(self):
        def f(n):
            return 0 if n.is_leaf else 1 + max(f(c) for c in n.children.values())
        return f(self.tree_)

    def rules(self):
        """Daftar aturan IF-THEN: (kondisi, kelas, n, benar, confidence)."""
        out = []

        def rec(node, conds):
            if node.is_leaf:
                cls = self.classes_[node.counts.argmax()]
                out.append({"Aturan": " DAN ".join(conds) if conds else "(akar)",
                            "Kelas": cls, "n": node.n,
                            "Benar": int(node.counts.max()),
                            "Confidence": round(node.counts.max() / node.n, 3) if node.n else np.nan})
                return
            if node.kind == "num":
                rec(node.children["le"], conds + [f"{node.feature} <= {node.threshold:.2f}"])
                rec(node.children["gt"], conds + [f"{node.feature} > {node.threshold:.2f}"])
            else:
                for v, ch in node.children.items():
                    rec(ch, conds + [f"{node.feature} = {v}"])
        rec(self.tree_, [])
        return pd.DataFrame(out)

    def export_text(self):
        lines = []

        def rec(node, ind):
            if node.is_leaf:
                lines.append(f"{'|   ' * ind}|--- kelas: {self.classes_[node.counts.argmax()]} "
                             f"(n={node.n}, salah={node.errors})")
                return
            if node.kind == "num":
                lines.append(f"{'|   ' * ind}|--- {node.feature} <= {node.threshold:.2f}")
                rec(node.children["le"], ind + 1)
                lines.append(f"{'|   ' * ind}|--- {node.feature} > {node.threshold:.2f}")
                rec(node.children["gt"], ind + 1)
            else:
                for v, ch in node.children.items():
                    lines.append(f"{'|   ' * ind}|--- {node.feature} = {v}")
                    rec(ch, ind + 1)
        rec(self.tree_, 0)
        return "\n".join(lines)

    def feature_importance(self):
        """Total pengurangan entropi tertimbang per atribut (dinormalisasi)."""
        imp = dict.fromkeys(self.feature_names_, 0.0)
        N = self.tree_.n

        def rec(node):
            if node.is_leaf:
                return
            ch = list(node.children.values())
            imp[node.feature] += node.n / N * (_entropy(node.counts) -
                                                sum(c.n / node.n * _entropy(c.counts) for c in ch))
            for c in ch:
                rec(c)
        rec(self.tree_)
        s = pd.Series(imp)
        return (s / s.sum()).sort_values(ascending=False) if s.sum() > 0 else s

    def plot(self, ax, fontsize=8, tr=None):
        """Gambar pohon dengan matplotlib (tanpa graphviz)."""
        import matplotlib.pyplot as plt  # noqa
        tr = tr or (lambda s: s)  # fungsi terjemahan label (opsional)
        palette = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]
        # tata letak: x = posisi daun berurutan, y = -depth
        pos, counter = {}, [0]

        def layout(node, d):
            if node.is_leaf:
                x = counter[0]; counter[0] += 1
            else:
                xs = [layout(c, d + 1) for c in node.children.values()]
                x = float(np.mean(xs))
            pos[id(node)] = (x, -d)
            return x
        layout(self.tree_, 0)

        def draw(node):
            x, y = pos[id(node)]
            if node.is_leaf:
                cls = int(node.counts.argmax())
                ax.text(x, y, f"{tr(self.classes_[cls])}\nn={node.n}, errors={node.errors}", ha="center", va="center",
                        fontsize=fontsize, bbox=dict(boxstyle="round", fc=palette[cls % 5], ec="k", alpha=.55))
                return
            txt = (f"{node.feature}\n<= {node.threshold:.2f}?" if node.kind == "num" else f"{node.feature}")
            ax.text(x, y, txt, ha="center", va="center", fontsize=fontsize,
                    bbox=dict(boxstyle="round", fc="white", ec="k"))
            labels = (["yes", "no"] if node.kind == "num" else [tr(str(v)) for v in node.children])
            for lab, ch in zip(labels, node.children.values()):
                cx, cy = pos[id(ch)]
                ax.plot([x, cx], [y - .12, cy + .12], "k-", lw=.8, zorder=0)
                ax.text((x + cx) / 2, (y + cy) / 2, lab, fontsize=fontsize - 1, ha="center",
                        bbox=dict(fc="white", ec="none", pad=.5))
                draw(ch)
        draw(self.tree_)
        ax.set_axis_off()
        ax.set_xlim(-.7, max(counter[0] - .3, 1))
        ax.set_ylim(-self.depth() - .5, .5)
