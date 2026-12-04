"""Menyusun notebook dari cells_part*.py dan menjalankannya (output tersimpan di .ipynb).
Dipakai karena Jupyter tidak tersedia di lingkungan kerja; hasil identik dengan 'Run all'."""
import sys, io, json, base64, re, traceback, contextlib, uuid, os
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
src = "\n".join((HERE / f"cells_part{i}.py").read_text() for i in (1, 2, 3, 4))
src = src.replace("# C45SOURCE", (HERE / "c45.py").read_text().replace('"""Implementasi', '# Implementasi C4.5 (salinan dari code/c45.py)\n"""Implementasi', 1))
cells, cur, kind = [], [], None
def flush():
    global cur, kind
    if kind and "".join(cur).strip(): cells.append((kind, "".join(cur).strip("\n")))
    cur, kind = [], None
for line in src.splitlines(keepends=True):
    if line.startswith("# %% [markdown]"): flush(); kind = "markdown"
    elif line.startswith("# %%"): flush(); kind = "code"
    else: cur.append(re.sub(r"^# ?", "", line) if kind == "markdown" else line)
flush()
ns = {"__name__": "__main__"}; os.chdir(HERE)
def b64fig():
    out = []
    for n in plt.get_fignums():
        b = io.BytesIO(); plt.figure(n).savefig(b, format="png", dpi=110, bbox_inches="tight"); out.append(base64.b64encode(b.getvalue()).decode())
    plt.close("all"); return out
import pandas as pd
def make_display(store):
    def display(*objs):
        for o in objs:
            d = {"text/plain": repr(o) if not isinstance(o, pd.DataFrame) else o.to_string()}
            if isinstance(o, (pd.DataFrame, pd.Series)): d["text/html"] = (o.to_frame() if isinstance(o, pd.Series) else o).to_html(max_rows=60)
            store.append({"output_type": "display_data", "data": d, "metadata": {}})
    return display
nb_cells, ec = [], 0
plt.show = lambda *a, **k: None
for ci, (k, s) in enumerate(cells):
    if k == "markdown":
        nb_cells.append({"cell_type": "markdown", "metadata": {}, "id": uuid.uuid4().hex[:8], "source": s.splitlines(keepends=True)}); continue
    ec += 1; outs = []; ns["display"] = make_display(outs); buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf): exec(compile(s, f"cell{ci}", "exec"), ns)
    except Exception:
        print(f"ERROR in cell {ci}:\n{s[:300]}\n", file=sys.stderr); traceback.print_exc(); sys.exit(1)
    stream = [{"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(keepends=True)}] if buf.getvalue() else []
    imgs = [{"output_type": "display_data", "data": {"image/png": b, "text/plain": ["<Figure>"]}, "metadata": {}} for b in b64fig()]
    nb_cells.append({"cell_type": "code", "metadata": {}, "id": uuid.uuid4().hex[:8], "execution_count": ec, "source": s.splitlines(keepends=True), "outputs": stream + outs + imgs})
    print(f"cell {ci} ok", file=sys.stderr)
nb = {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "analisis_ketahanan_digital_batam.ipynb"; out.write_text(json.dumps(nb, ensure_ascii=False, indent=1)); print("saved", out)
