"""
Rebuild the benchmark tables of docs/paper/appendix_results.tex from the
per-seed result files outputs/results/benchmark/<dataset>/<model>_eval.csv.

    python scripts/make_appendix_tables.py            # rewrite the .tex in place
    python scripts/make_appendix_tables.py --dry-run  # print the new rows only

Every number: 3 decimals (mean ± std, std over seeds with ddof=0).
Bold = best mean, underline = second best (ranked on the printed value, so
equal printed values share a mark). ° = NOT significantly different from
CEM (ours): two-sided Wilcoxon signed-rank test paired by seed, p >= 0.05.

Only the rows between \\midrule and \\bottomrule of the tables listed in
TABLES are replaced; captions and everything else are left as they are.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "outputs" / "results" / "benchmark"
TEX = ROOT / "docs" / "paper" / "appendix_results.tex"
OURS = "cem"
ALPHA = 0.05

MODELS = [("cbm", "CBM"), ("cem", "CEM (ours)"), ("cem_linear", "CEM-Linear"),
          ("cem_linear_noln", "CEM-Linear (no LN)"), ("cem_linear_raw", "CEM-Linear (raw units)"),
          ("binned5", "Binned, $k{=}5$"), ("binned10", "Binned, $k{=}10$"), ("binned15", "Binned, $k{=}15$")]

ZERO = lambda m: [f"zero_task_{m}", f"zero_interv0_{m}", f"zero_interv_{m}", f"nonzero_interv_{m}"]
LIDC_RAW = [("subtlety", "Subtlety", "1--5"), ("sphericity", "Sphericity", "2--5"),
            ("margin", "Margin", "1--5"), ("lobulation", "Lobulation", "1--4.7"),
            ("spiculation", "Spiculation", "1--5"), ("texture", "Texture", "1--5"),
            ("diameter", "Diameter", "4.5--46.8 mm"), ("volume", "Volume", "26--19{,}179 mm$^3$"),
            ("surface_area", "Surface area", "38--5{,}391 mm$^2$")]

# label -> (dataset, [(column, direction)]) ; direction: "min", "max" or None (no highlight)
TABLES = {
    "tab:app-mnist": ("mnist", [("task_mae", "min"), ("interv_mae", "min"),
                                ("DIGIT_MAE", "min"), ("concept_acc", "max")]),
    "tab:app-mnist-zero": ("mnist", [(c, "min") for c in ZERO("mae")]),
    "tab:app-pendulum": ("pendulum", [("task_mae", "min"), ("interv_mae", "min"),
                                      ("concept_mae_raw_theta", "min"), ("concept_mae_raw_phi", "min"),
                                      ("concept_acc", "max")]),
    "tab:app-pendulum-zero": ("pendulum", [(c, "min") for c in ZERO("mae")]),
    "tab:app-pendulum-swap": ("pendulum", [("interv_mae", "min"), ("swap_mae", "min"), ("swapA_mae", None)]),
    "tab:app-lidc": ("lidc", [("task_bacc", "max"), ("interv_bacc", "max"), ("concept_mae_rel", "min")]),
    "tab:app-lidc-zero": ("lidc", [(c, "max") for c in ZERO("bacc")]),
    "tab:app-lidc-swap": ("lidc", [("interv_bacc", "max"), ("swap_bacc", "max"), ("swapA_bacc", None)]),
}


def load(dataset):
    out = {}
    for key, _ in MODELS:
        df = pd.read_csv(RES / dataset / f"{key}_eval.csv").sort_values("seed").set_index("seed")
        if dataset == "mnist":
            df["DIGIT_MAE"] = (df["concept_mae_raw_digit_a"] + df["concept_mae_raw_digit_b"]) / 2
        out[key] = df
    return out


def fmt(x):
    s = f"{x:,.3f}".replace(",", "{,}")
    return "0.000" if s == "-0.000" else s


def not_significant(data, key, col):
    """True if `key` is NOT significantly different from OURS on `col`."""
    if key == OURS or col not in data[OURS] or data[OURS][col].isna().all():
        return False
    a, b = data[OURS][col].align(data[key][col], join="inner")
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    if np.allclose(a.values, b.values):
        return True
    return wilcoxon(a, b).pvalue >= ALPHA


def marks(values, direction):
    """values: {key: printed mean string or None} -> {key: 'best'|'second'|None}"""
    if direction is None:
        return {}
    num = {k: float(v.replace("{,}", "")) for k, v in values.items() if v is not None}
    levels = sorted(set(num.values()), reverse=(direction == "max"))
    rank = {v: i for i, v in enumerate(levels)}
    return {k: ("best", "second")[rank[v]] if rank[v] < 2 else None for k, v in num.items()}


def cell(mean, std, mark, circ):
    body = mean if std is None else f"{mean} \\pm {std}"
    if mark == "best":
        body = f"\\mathbf{{{body}}}"
    elif mark == "second":
        body = f"\\underline{{{body}}}"
    sup = "^{\\circ}" if circ else ""
    return f"${body}{sup}$"


def model_table(data, cols):
    printed, cells = {}, {}
    for col, _ in cols:
        printed[col] = {}
        for key, _ in MODELS:
            s = data[key][col] if col in data[key] else None
            printed[col][key] = None if s is None or s.isna().all() else (fmt(s.mean()), fmt(s.std(ddof=0)))
    rows = []
    for key, name in MODELS:
        out = [name]
        for col, direction in cols:
            m = marks({k: (v[0] if v else None) for k, v in printed[col].items()}, direction)
            v = printed[col][key]
            out.append("---" if v is None else cell(v[0], v[1], m.get(key), not_significant(data, key, col)))
        rows.append(" & ".join(out) + r" \\")
    return rows


def lidc_raw_table(data):
    rows = []
    for c, name, rng in LIDC_RAW:
        col = f"concept_mae_raw_{c}"
        printed = {k: fmt(data[k][col].mean()) for k, _ in MODELS}
        m = marks(printed, "min")
        rows.append(" & ".join([name, rng] + [cell(printed[k], None, m.get(k), not_significant(data, k, col))
                                              for k, _ in MODELS]) + r" \\")
    return rows


def replace_body(tex, label, rows):
    i = tex.index(f"\\label{{{label}}}")
    a = tex.index("\\midrule\n", i) + len("\\midrule\n")
    b = tex.index("\\bottomrule", a)
    return tex[:a] + "\n".join(rows) + "\n" + tex[b:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cache = {d: load(d) for d in ("mnist", "pendulum", "lidc")}
    tex = TEX.read_text()
    new = {lab: model_table(cache[ds], cols) for lab, (ds, cols) in TABLES.items()}
    new["tab:app-lidc-raw"] = lidc_raw_table(cache["lidc"])
    for lab, rows in new.items():
        if args.dry_run:
            print(f"% {lab}\n" + "\n".join(rows) + "\n")
        tex = replace_body(tex, lab, rows)

    # captions: mention the underline
    tex = tex.replace("Bold: best mean. $^{\\circ}$",
                      "Bold: best mean; underlined: second best. $^{\\circ}$")
    tex = tex.replace("Bold: lowest error. $^{\\circ}$",
                      "Bold: lowest error; underlined: second lowest. $^{\\circ}$")
    if not args.dry_run:
        TEX.write_text(tex)
        print(f"rewrote {len(new)} tables in {TEX}")


if __name__ == "__main__":
    main()
