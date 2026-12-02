
import argparse
import itertools
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.oneway import anova_oneway

warnings.filterwarnings("ignore")

# =====================================================================================
# CONFIG
# =====================================================================================
DIMS = {  # code: (label, number of items)
    "GE": ("Green Energy", 5),
    "WM": ("Waste Management", 5),
    "WST": ("Water Management", 5),
    "GM": ("Green Management & Audit", 5),
    "GI": ("Green Infrastructure", 5),
    "EA": ("Environmental Awareness", 5),
    "GG": ("Greenery & Biodiversity", 5),
    "CS": ("Campus Cleanliness & Sanitation", 5),
    "ES": ("Stakeholder Engagement", 5),
    "QL": ("Quality of Life", 6),
}
GREEN = ["GE", "WM", "WST", "GM", "GI", "EA", "GG"]          # the seven green dimensions
CONTEXT = ["CS", "ES"]                                        # campus-condition constructs
PREDICTORS = GREEN + CONTEXT
REVERSE = ["GE4", "WM3", "WST5", "GM2", "EA4", "GG5", "CS5", "ES5", "QL4"]
MIN_FRAC = 0.60
REGION_MAP = {"Kasaragod": "North", "Kannur": "North", "Kozhikode": "North", "Palakkad": "North",
              "Thrissur": "Central", "Ernakulam": "Central", "Kottayam": "Central",
              "Alappuzha": "South", "Kollam": "South", "Thiruvananthapuram": "South"}
LEVEL_ORDER = ["UG", "PG", "Research Scholar", "Faculty", "Senior Faculty", "Administrative/Technical"]
LEVEL_SHORT = {"Research Scholar": "Res. Scholar", "Senior Faculty": "Sr. Faculty",
               "Administrative/Technical": "Admin/Tech"}
TYPE_ORDER = ["Government", "Aided", "Private/Self-financing"]
SEED = 20261113

COLORS = {"GE": "#1f77b4", "WST": "#ff7f0e", "WM": "#2ca02c", "GM": "#d62728", "GI": "#9467bd",
          "EA": "#17becf", "GG": "#e377c2", "CS": "#8c564b", "ES": "#bcbd22", "QL": "#4d4d4d"}
HATCH = {"GE": "", "WST": "//", "WM": "..", "GM": "xx", "GI": "\\\\", "EA": "++", "GG": "oo",
         "CS": "--", "ES": "||", "QL": ""}
TYPE_COLORS = {"Government": "#1f77b4", "Aided": "#2ca02c", "Private/Self-financing": "#ff7f0e"}

_fonts = {f.name for f in font_manager.fontManager.ttflist}
# Times New Roman (falls back to the metric-compatible Liberation Serif / Tinos where TNR is not installed), all text bold
SERIF = next((f for f in ["Times New Roman", "Liberation Serif", "Tinos", "DejaVu Serif"] if f in _fonts), "serif")
plt.rcParams.update({
    "font.family": SERIF, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
    "mathtext.fontset": "stix", "font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
})


# =====================================================================================
# helpers
# =====================================================================================
def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."


def fmt_p(p):
    return "< .001" if p < .001 else f"= {p:.3f}".replace("0.", ".", 1) if p < 1 else "= 1.000"


def save(fig, outdir, name):
    os.makedirs(os.path.join(outdir, "figures"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, "figures", f"{name}.{ext}"))
    plt.close(fig)


def short_level(x):
    return LEVEL_SHORT.get(x, x)


# =====================================================================================
# data
# =====================================================================================
def load(path):
    df = pd.read_excel(path, sheet_name="Sheet1")
    need = ["Institution_ID", "Institution_Type", "District", "Respondent_Type", "Gender", "Academic_Level"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        sys.exit(f"Missing columns: {miss}")
    # fill the few blank districts from the institution (each institution sits in one district)
    dmap = df.dropna(subset=["District"]).groupby("Institution_ID")["District"].agg(lambda s: s.mode().iat[0])
    df["District"] = df["District"].fillna(df["Institution_ID"].map(dmap))
    df["Region"] = df["District"].map(REGION_MAP)
    df["Gender"] = df["Gender"].replace({"Non-binary/Prefer not to say": "Non-binary / not reported"}).fillna("Not reported")
    for c in REVERSE:
        df[c] = 6 - df[c]
    for k, (_, n) in DIMS.items():
        cols = [f"{k}{i}" for i in range(1, n + 1)]
        answered = df[cols].notna().sum(axis=1)
        df["S_" + k] = np.where(answered >= np.ceil(MIN_FRAC * n), df[cols].mean(axis=1), np.nan)
    g = df[["S_" + k for k in GREEN]]
    df["GCI15"] = np.where(g.notna().all(axis=1), g.mean(axis=1), np.nan)      # equal weights, 1-5
    df["GCI"] = (df["GCI15"] - 1) / 4 * 100                                     # 0-100
    return df


def item_cols(k):
    return [f"{k}{i}" for i in range(1, DIMS[k][1] + 1)]


ALL_ITEMS = [c for k in DIMS for c in item_cols(k)]


# =====================================================================================
# Table 2 + sample description
# =====================================================================================
def sample_tables(df):
    t2 = pd.DataFrame([
        ("Respondent records", len(df)), ("Questionnaire items", len(ALL_ITEMS)),
        ("Green-campus dimensions", len(GREEN)), ("Campus-condition constructs (CS, ES)", len(CONTEXT)),
        ("Outcome construct (QoL)", 1), ("Higher education institutions", df.Institution_ID.nunique()),
        ("Districts / regions", f"{df.District.nunique()} / {df.Region.nunique()}"),
        ("Students", int((df.Respondent_Type == "Student").sum())),
        ("Faculty members", int((df.Respondent_Type == "Faculty").sum())),
        *[(f"{t} institutions (respondents)", int((df.Institution_Type == t).sum())) for t in TYPE_ORDER],
        ("Item values missing", int(df[ALL_ITEMS].isna().sum().sum())),
        ("Respondents with >= 1 missing item", int(df[ALL_ITEMS].isna().any(axis=1).sum())),
    ], columns=["Dataset characteristic", "Value"])
    inst = (df.groupby(["Institution_ID", "Institution_Type", "District", "Region"])
              .agg(Respondents=("SI.NO", "size"),
                   Students=("Respondent_Type", lambda s: (s == "Student").sum()),
                   Faculty=("Respondent_Type", lambda s: (s == "Faculty").sum())).reset_index())
    demo = []
    for var in ["Respondent_Type", "Institution_Type", "Region", "Gender", "Academic_Level"]:
        vc = df[var].value_counts(dropna=False)
        for lvl, n in vc.items():
            demo.append((var, lvl, int(n), round(100 * n / len(df), 1)))
    demo = pd.DataFrame(demo, columns=["Variable", "Category", "n", "%"])
    miss = pd.DataFrame({"Item": ALL_ITEMS, "Missing n": [int(df[c].isna().sum()) for c in ALL_ITEMS]})
    miss["Missing %"] = (100 * miss["Missing n"] / len(df)).round(1)
    return t2, inst, demo, miss.sort_values("Missing n", ascending=False)


# =====================================================================================
# measurement: alpha, CR, AVE, HTMT, Fornell-Larcker, descriptives
# =====================================================================================
def cronbach(x):
    x = x.dropna()
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(ddof=1).sum() / x.sum(axis=1).var(ddof=1))


def one_factor(x):
    """Principal-axis one-factor loadings on the correlation matrix (listwise)."""
    R = np.corrcoef(x.values.T)
    h = 1 - 1 / np.diag(np.linalg.inv(R))
    for _ in range(300):
        Rr = R.copy()
        np.fill_diagonal(Rr, h)
        w, v = np.linalg.eigh(Rr)
        l = v[:, -1] * np.sqrt(w[-1])
        l = l if l.sum() > 0 else -l
        h = np.clip(l ** 2, 0.005, 0.995)
    return l


def measurement(df):
    rows, load_rows = [], []
    for k in DIMS:
        cols = item_cols(k)
        x = df[cols].dropna()
        l = one_factor(x)
        th = 1 - l ** 2
        CR = l.sum() ** 2 / (l.sum() ** 2 + th.sum())
        AVE = (l ** 2).mean()
        rows.append([k, DIMS[k][0], len(cols), len(x), df["S_" + k].mean(), df["S_" + k].std(), cronbach(df[cols]), CR, AVE])
        for c, v in zip(cols, l):
            rest = df[[z for z in cols if z != c]].mean(axis=1)
            load_rows.append([k, c, c in REVERSE, df[c].mean(), df[c].std(), v, df[c].corr(rest)])
    meas = pd.DataFrame(rows, columns=["Code", "Construct", "Items", "n (listwise)", "Mean", "SD", "Cronbach alpha", "CR", "AVE"])
    loads = pd.DataFrame(load_rows, columns=["Construct", "Item", "Reverse-keyed", "Mean", "SD", "Loading", "Corrected item-total r"])
    # HTMT from pairwise item correlations
    R = df[ALL_ITEMS].corr()
    K = list(DIMS)

    def htmt(a, b):
        ia, ib = item_cols(a), item_cols(b)
        mono = lambda I: R.loc[I, I].values[np.triu_indices(len(I), 1)].mean()
        return R.loc[ia, ib].values.mean() / np.sqrt(mono(ia) * mono(ib))
    H = pd.DataFrame([[htmt(a, b) if a != b else np.nan for b in K] for a in K], index=K, columns=K)
    # Fornell-Larcker
    C = df[["S_" + k for k in K]].corr()
    C.index = C.columns = K
    FL = C.copy()
    for k in K:
        FL.loc[k, k] = np.sqrt(meas.set_index("Code").loc[k, "AVE"])
    return meas, loads, H, FL, C


def optional_cfa(df, outdir):
    """Latent measurement model (listwise deletion) -- reports fit indices."""
    try:
        import semopy
    except ImportError:
        return None
    x = df[ALL_ITEMS].dropna()
    desc = "\n".join(f"{k} =~ " + " + ".join(item_cols(k)) for k in DIMS)
    m = semopy.Model(desc)
    m.fit(x)
    s = semopy.calc_stats(m).T
    s.columns = ["Value"]
    s.loc["n (listwise)"] = len(x)
    return s.reset_index().rename(columns={"index": "Fit statistic"})


# =====================================================================================
# RII and Friedman
# =====================================================================================
def rii_tables(df):
    items = []
    for k in DIMS:
        for c in item_cols(k):
            x = df[c].dropna()
            items.append([k, DIMS[k][0], c, c in REVERSE, len(x), x.sum() / (5 * len(x))])
    it = pd.DataFrame(items, columns=["Code", "Dimension", "Item", "Reverse-keyed", "Valid n", "RII"])
    it["Rank"] = it["RII"].rank(ascending=False, method="min").astype(int)
    dim = (it.groupby(["Code", "Dimension"], sort=False)["RII"].mean().reset_index())
    dim["Rank (all 10)"] = dim["RII"].rank(ascending=False, method="min").astype(int)
    g = dim[dim.Code.isin(GREEN)].copy()
    g["Rank (7 green)"] = g["RII"].rank(ascending=False, method="min").astype(int)
    dim = dim.merge(g[["Code", "Rank (7 green)"]], on="Code", how="left")
    grp = []
    for var in ["Respondent_Type", "Institution_Type", "Region"]:
        for lvl, sub in df.groupby(var):
            for k in GREEN + CONTEXT + ["QL"]:
                cols = item_cols(k)
                grp.append([var, lvl, k, np.nanmean([sub[c].dropna().sum() / (5 * sub[c].notna().sum()) for c in cols])])
    grp = pd.DataFrame(grp, columns=["Group variable", "Group", "Code", "RII"])
    grp = grp.pivot_table(index=["Group variable", "Group"], columns="Code", values="RII").round(3).reset_index()
    return it, dim, grp


def friedman_block(df):
    cols = ["S_" + k for k in GREEN]
    X = df[cols].dropna()
    N, k = X.shape
    res = stats.friedmanchisquare(*[X[c] for c in cols])
    ranks = X.rank(axis=1).mean()
    W = res.statistic / (N * (k - 1))
    tab = pd.DataFrame({"Code": GREEN, "Dimension": [DIMS[g][0] for g in GREEN],
                        "Mean rank": [ranks["S_" + g] for g in GREEN],
                        "Median": [X["S_" + g].median() for g in GREEN]})
    tab["Rank"] = tab["Mean rank"].rank(ascending=False, method="min").astype(int)
    summ = pd.DataFrame([["Friedman chi-square (df = 6)", res.statistic], ["p-value", res.pvalue],
                         ["N (complete on all 7)", N], ["Kendall's W", W]], columns=["Statistic", "Value"])
    # post-hoc Wilcoxon + Holm
    pairs = list(itertools.combinations(GREEN, 2))
    ph = []
    for a, b in pairs:
        d = X["S_" + a] - X["S_" + b]
        p = stats.wilcoxon(d, zero_method="wilcox").pvalue if (d != 0).any() else 1.0
        ph.append([a, b, d.median(), d.mean(), p])
    ph = pd.DataFrame(ph, columns=["Dim A", "Dim B", "Median diff (A-B)", "Mean diff (A-B)", "p (Wilcoxon)"])
    ph["p (Holm)"] = multipletests(ph["p (Wilcoxon)"], method="holm")[1]
    ph["Significant (Holm)"] = ph["p (Holm)"] < .05
    return tab, summ, ph, res, W, N


# =====================================================================================
# correlations
# =====================================================================================
def corr_block(df):
    cols = ["S_" + k for k in GREEN + CONTEXT] + ["GCI", "S_QL"]
    names = GREEN + CONTEXT + ["GCI", "QL"]
    r = pd.DataFrame(index=names, columns=names, dtype=float)
    p = r.copy()
    n = r.copy()
    for a, ca in zip(names, cols):
        for b, cb in zip(names, cols):
            if ca == cb:
                r.loc[a, b], p.loc[a, b], n.loc[a, b] = 1.0, 0.0, df[ca].notna().sum()
                continue
            t = df[[ca, cb]].dropna()
            rr, pp = stats.pearsonr(t[ca], t[cb])
            r.loc[a, b], p.loc[a, b], n.loc[a, b] = rr, pp, len(t)
    sp = df[cols].corr(method="spearman")
    sp.index = sp.columns = names
    return r, p, n, sp


# =====================================================================================
# group differences
# =====================================================================================
def oneway(df, y, g, order=None):
    t = df[[y, g]].dropna()
    cats = order if order else sorted(t[g].unique())
    cats = [c for c in cats if (t[g] == c).sum() > 1]
    groups = [t.loc[t[g] == c, y].values for c in cats]
    F, p = stats.f_oneway(*groups)
    gm = t[y].mean()
    ssb = sum(len(x) * (x.mean() - gm) ** 2 for x in groups)
    sst = ((t[y] - gm) ** 2).sum()
    H, pk = stats.kruskal(*groups)
    pw = anova_oneway(groups, use_var="unequal", welch_correction=True).pvalue
    d1, d2 = len(cats) - 1, len(t) - len(cats)
    gs = pd.DataFrame({g: cats, "n": [len(x) for x in groups], "Mean": [x.mean() for x in groups],
                       "SD": [x.std(ddof=1) for x in groups]})
    gs["CI low"] = gs["Mean"] - stats.t.ppf(.975, gs["n"] - 1) * gs["SD"] / np.sqrt(gs["n"])
    gs["CI high"] = gs["Mean"] + stats.t.ppf(.975, gs["n"] - 1) * gs["SD"] / np.sqrt(gs["n"])
    return dict(F=F, p=p, eta2=ssb / sst, df1=d1, df2=d2, p_welch=pw, H=H, p_kw=pk, N=len(t)), gs


def group_tests(df):
    specs = [("Academic_Level", LEVEL_ORDER), ("Institution_Type", TYPE_ORDER), ("Region", ["North", "Central", "South"]),
             ("Respondent_Type", ["Student", "Faculty"]), ("Gender", ["Female", "Male", "Non-binary / not reported"]),
             ("Institution_ID", None)]
    outs = {"GCI": "Green Campus Index (GCI)", "S_QL": "Quality of life"}
    rows, gstats, tukey = [], {}, []
    for y, ylab in outs.items():
        for g, order in specs:
            r, gs = oneway(df, y, g, order)
            rows.append([ylab, g, r["N"], r["df1"], r["df2"], r["F"], r["p"], r["eta2"], r["p_welch"], r["H"], r["p_kw"]])
            gstats[(y, g)] = (r, gs)
            if r["p"] < .05 and g != "Institution_ID":
                t = df[[y, g]].dropna()
                if order:
                    t = t[t[g].isin(order)]
                tk = pairwise_tukeyhsd(t[y], t[g])
                tt = pd.DataFrame(tk._results_table.data[1:], columns=tk._results_table.data[0])
                tt.insert(0, "Outcome", ylab)
                tt.insert(1, "Factor", g)
                tukey.append(tt)
        # institution-level check for institution-level factors (n = 10)
        for g in ["Institution_Type", "Region"]:
            m = df.groupby("Institution_ID").agg(v=(y, "mean"), f=(g, "first"))
            gr = [x.v.values for _, x in m.groupby("f")]
            if all(len(x) > 0 for x in gr) and len(gr) > 1:
                F, p = stats.f_oneway(*gr)
                H, pk = stats.kruskal(*gr)
                rows.append([ylab, g + " (institution means, n=10)", len(m), len(gr) - 1, len(m) - len(gr), F, p, np.nan, np.nan, H, pk])
    tab = pd.DataFrame(rows, columns=["Outcome", "Factor", "N", "df1", "df2", "F", "p", "eta2", "p (Welch)", "Kruskal H", "p (Kruskal)"])
    tuk = pd.concat(tukey, ignore_index=True) if tukey else pd.DataFrame()
    return tab, gstats, tuk


def icc_table(df):
    out = []
    for y, lab in [("GCI", "Green Campus Index (GCI)"), ("S_QL", "Quality of life"), ("S_CS", "Cleanliness"), ("S_ES", "Engagement")]:
        t = df[[y, "Institution_ID"]].dropna()
        g = t.groupby("Institution_ID")[y]
        k, N = g.ngroups, len(t)
        n0 = (N - (g.size() ** 2).sum() / N) / (k - 1)
        msb = (g.size() * (g.mean() - t[y].mean()) ** 2).sum() / (k - 1)
        msw = ((t[y] - g.transform("mean")) ** 2).sum() / (N - k)
        icc = (msb - msw) / (msb + (n0 - 1) * msw)
        out.append([lab, icc, 1 + (n0 - 1) * max(icc, 0), stats.f_oneway(*[x.values for _, x in g]).pvalue])
    return pd.DataFrame(out, columns=["Variable", "ICC(1) (institution)", "Design effect", "p (between institutions)"])


# =====================================================================================
# regression (QoL ~ 9 predictors), clustered by institution
# =====================================================================================
def regression_block(df):
    cols = ["S_" + k for k in PREDICTORS]
    d = df.dropna(subset=cols + ["S_QL", "Institution_ID"]).copy()
    labels = {"S_" + k: DIMS[k][0] for k in PREDICTORS}
    z = d[cols + ["S_QL"]].apply(lambda s: (s - s.mean()) / s.std())
    form = "S_QL ~ " + " + ".join(cols)
    kw = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["Institution_ID"])[0], "use_correction": True}, use_t=True)
    m = smf.ols(form, d).fit()
    mc = smf.ols(form, d).fit(**kw)
    mz = smf.ols(form, z).fit()
    X = sm.add_constant(d[cols])
    vif = {c: variance_inflation_factor(X.values, i) for i, c in enumerate(X.columns) if c != "const"}
    ci = mc.conf_int()
    tab = pd.DataFrame({"Predictor": ["Intercept"] + [labels[c] for c in cols],
                        "B": mc.params.values, "SE (cluster-robust)": mc.bse.values, "SE (OLS)": m.bse.values,
                        "Std. beta": [np.nan] + [mz.params[c] for c in cols],
                        "95% CI low": ci[0].values, "95% CI high": ci[1].values,
                        "p (cluster-robust)": mc.pvalues.values, "p (OLS)": m.pvalues.values,
                        "VIF": [np.nan] + [vif[c] for c in cols]})
    fit = pd.DataFrame([["n", len(d)], ["R2", m.rsquared], ["Adj. R2", m.rsquared_adj],
                        ["F (OLS)", m.fvalue], ["p (F)", m.f_pvalue], ["Clusters (institutions)", d.Institution_ID.nunique()]],
                       columns=["Statistic", "Value"])
    # with controls
    form2 = form + " + C(Respondent_Type) + C(Gender) + C(Institution_Type)"
    m2 = smf.ols(form2, d).fit(**kw)
    tab2 = pd.DataFrame({"Term": m2.params.index, "B": m2.params.values, "SE (cluster-robust)": m2.bse.values,
                         "p": m2.pvalues.values})
    # bivariate GCI -> QoL
    d1 = df.dropna(subset=["GCI15", "S_QL"]).copy()
    mb = smf.ols("S_QL ~ GCI15", d1).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d1["Institution_ID"])[0], "use_correction": True}, use_t=True)
    zz = d1[["GCI15", "S_QL"]].apply(lambda s: (s - s.mean()) / s.std())
    biv = pd.DataFrame([["GCI (1-5) -> QoL", mb.params["GCI15"], mb.bse["GCI15"], smf.ols("S_QL ~ GCI15", zz).fit().params["GCI15"],
                         mb.pvalues["GCI15"], mb.rsquared, len(d1)]],
                       columns=["Model", "B", "SE (cluster-robust)", "Std. beta", "p", "R2", "n"])
    return tab, fit, tab2, biv, m


# =====================================================================================
# path model (SEM on construct scores) and mediation
# =====================================================================================
def sem_block(df):
    import semopy
    cols = ["S_" + k for k in PREDICTORS] + ["S_QL"]
    d = df[cols].dropna().copy()
    d.columns = PREDICTORS + ["QL"]
    mod = ("CS ~ " + " + ".join(GREEN) + "\nES ~ " + " + ".join(GREEN) +
           "\nQL ~ " + " + ".join(GREEN) + " + CS + ES\nCS ~~ ES")
    m = semopy.Model(mod)
    m.fit(d)
    est = m.inspect(std_est=True)
    paths = est[est.op == "~"][["lval", "rval", "Estimate", "Std. Err", "Est. Std", "p-value"]].copy()
    paths.columns = ["Outcome", "Predictor", "B", "SE", "Std. beta", "p"]
    paths["Sig."] = paths["p"].map(stars)
    r2 = {}
    for dv in ["CS", "ES", "QL"]:
        xs = GREEN + (["CS", "ES"] if dv == "QL" else [])
        r2[dv] = smf.ols(f"{dv} ~ " + " + ".join(xs), d).fit().rsquared
    r2 = pd.DataFrame({"Endogenous variable": list(r2), "R2": list(r2.values()), "n": len(d)})
    return paths, r2, len(d)


def _ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _med(a):
    gp, cs, es, ql = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    one = np.ones(len(a))
    a1 = _ols(np.c_[one, gp], cs)[1]
    a2 = _ols(np.c_[one, gp], es)[1]
    b = _ols(np.c_[one, gp, cs, es], ql)
    tot = _ols(np.c_[one, gp], ql)[1]
    return np.array([a1, a2, b[2], b[3], b[1], a1 * b[2], a2 * b[3], a1 * b[2] + a2 * b[3], tot])


MED_NAMES = ["a1 (GCI -> Cleanliness)", "a2 (GCI -> Engagement)", "b1 (Cleanliness -> QoL)", "b2 (Engagement -> QoL)",
             "c' (direct GCI -> QoL)", "Indirect via Cleanliness", "Indirect via Engagement", "Total indirect", "Total effect c"]


def mediation_block(df, B=5000, Bc=2000):
    d = df.dropna(subset=["GCI15", "S_CS", "S_ES", "S_QL", "Institution_ID"]).copy()
    A = d[["GCI15", "S_CS", "S_ES", "S_QL"]].values
    est = _med(A)
    rng = np.random.default_rng(SEED)
    boot = np.array([_med(A[rng.integers(0, len(A), len(A))]) for _ in range(B)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    groups = [A[(d["Institution_ID"] == g).values] for g in d["Institution_ID"].unique()]
    bc = []
    for _ in range(Bc):
        idx = rng.integers(0, len(groups), len(groups))
        bc.append(_med(np.vstack([groups[i] for i in idx])))
    bc = np.array(bc)
    lc, hc = np.percentile(bc, [2.5, 97.5], axis=0)
    # p-value for a/b paths from OLS (respondent level)
    tab = pd.DataFrame({"Effect": MED_NAMES, "Estimate (unstandardised)": est,
                        f"95% CI respondent bootstrap (B={B})": [f"[{a:.3f}, {b:.3f}]" for a, b in zip(lo, hi)],
                        "Excludes 0 (respondent)": (lo > 0) | (hi < 0),
                        f"95% CI institution-cluster bootstrap (B={Bc})": [f"[{a:.3f}, {b:.3f}]" for a, b in zip(lc, hc)],
                        "Excludes 0 (cluster)": (lc > 0) | (hc < 0)})
    Z = (d[["GCI15", "S_CS", "S_ES", "S_QL"]] - d[["GCI15", "S_CS", "S_ES", "S_QL"]].mean()) / d[["GCI15", "S_CS", "S_ES", "S_QL"]].std()
    std = pd.DataFrame([["Std. total effect GCI -> QoL", _ols(np.c_[np.ones(len(Z)), Z["GCI15"]], Z["S_QL"])[1]],
                        ["Std. a1", _ols(np.c_[np.ones(len(Z)), Z["GCI15"]], Z["S_CS"])[1]],
                        ["Std. a2", _ols(np.c_[np.ones(len(Z)), Z["GCI15"]], Z["S_ES"])[1]],
                        ["n", len(d)]], columns=["Statistic", "Value"])
    return tab, std, est, (lo, hi), (lc, hc)


# =====================================================================================
# sensitivity: re-score without the weakest items (loading < 0.40) and repeat the key models
# =====================================================================================
def sensitivity_block(df, loads, B, Bc, cut=0.40):
    drop = list(loads.loc[loads["Loading"] < cut, "Item"])
    d = df.copy()
    rel = []
    for k, (_, n) in DIMS.items():
        cols = [c for c in item_cols(k) if c not in drop]
        ans = d[cols].notna().sum(axis=1)
        d["S_" + k] = np.where(ans >= np.ceil(MIN_FRAC * len(cols)), d[cols].mean(axis=1), np.nan)
        x = d[cols].dropna()
        l = one_factor(x)
        th = 1 - l ** 2
        rel.append([k, DIMS[k][0], len(cols), cronbach(d[cols]), l.sum() ** 2 / (l.sum() ** 2 + th.sum()), (l ** 2).mean()])
    g = d[["S_" + k for k in GREEN]]
    d["GCI15"] = np.where(g.notna().all(axis=1), g.mean(axis=1), np.nan)
    d["GCI"] = (d["GCI15"] - 1) / 4 * 100
    rel = pd.DataFrame(rel, columns=["Code", "Construct", "Items kept", "Cronbach alpha", "CR", "AVE"])
    reg, fit, _, biv, _ = regression_block(d)
    med = mediation_block(d, B, Bc)[0]
    dropped = loads[loads["Item"].isin(drop)][["Construct", "Item", "Reverse-keyed", "Loading"]]
    return dropped, rel, reg, fit, biv, med


# =====================================================================================
# GCI by institution + weighting sensitivity
# =====================================================================================
def gci_block(df, friedman_tab):
    d = df.dropna(subset=["GCI"]).copy()
    g = d.groupby(["Institution_ID", "Institution_Type"])["GCI"].agg(["mean", "std", "count"]).reset_index()
    g["SE"] = g["std"] / np.sqrt(g["count"])
    g["CI low"] = g["mean"] - stats.t.ppf(.975, g["count"] - 1) * g["SE"]
    g["CI high"] = g["mean"] + stats.t.ppf(.975, g["count"] - 1) * g["SE"]
    g["Rank"] = g["mean"].rank(ascending=False, method="min").astype(int)
    g = g.rename(columns={"mean": "GCI (0-100)", "std": "SD", "count": "n"}).sort_values("Rank")
    # sensitivity: equal vs Friedman-rank weights vs pooled-item
    w = friedman_tab.set_index("Code")["Mean rank"]
    w = (w / w.sum()).reindex(GREEN)
    d2 = df.dropna(subset=["S_" + k for k in GREEN]).copy()
    d2["GCI_equal"] = (d2[["S_" + k for k in GREEN]].mean(axis=1) - 1) / 4 * 100
    d2["GCI_rankw"] = (sum(d2["S_" + k] * w[k] for k in GREEN) - 1) / 4 * 100
    items = [c for k in GREEN for c in item_cols(k)]
    d2["GCI_items"] = (d2[items].mean(axis=1) - 1) / 4 * 100
    s = d2.groupby("Institution_ID")[["GCI_equal", "GCI_rankw", "GCI_items"]].mean()
    s.columns = ["Equal weights (main)", "Friedman-rank weights", "Pooled-item mean"]
    sens = s.copy()
    sens["Rank (equal)"] = s.iloc[:, 0].rank(ascending=False).astype(int)
    sens["Rank (rank-w)"] = s.iloc[:, 1].rank(ascending=False).astype(int)
    sens["Rank (pooled)"] = s.iloc[:, 2].rank(ascending=False).astype(int)
    rho = pd.DataFrame([["Equal vs Friedman-rank weights", stats.spearmanr(s.iloc[:, 0], s.iloc[:, 1])[0]],
                        ["Equal vs pooled-item mean", stats.spearmanr(s.iloc[:, 0], s.iloc[:, 2])[0]]],
                       columns=["Comparison (institution ranks)", "Spearman rho"])
    wt = pd.DataFrame({"Code": GREEN, "Dimension": [DIMS[k][0] for k in GREEN], "Equal weight": 1 / 7, "Friedman-rank weight": w.values})
    F, p = stats.f_oneway(*[x["GCI"].values for _, x in d.groupby("Institution_ID")])
    return g.reset_index(drop=True), sens.reset_index(), rho, wt, (F, p)


# =====================================================================================
# FIGURES
# =====================================================================================
def fig_demographics(df, outdir):
    specs = [("a", "Academic_Level", LEVEL_ORDER, "Academic level"), ("b", "Gender", ["Female", "Male", "Non-binary / not reported", "Not reported"], "Gender"),
             ("c", "Institution_Type", TYPE_ORDER, "Institution type"), ("d", "Region", ["North", "Central", "South"], "Region"),
             ("e", "Respondent_Type", ["Student", "Faculty"], "Respondent category")]
    pal = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf"]
    for tag, var, order, lab in specs:
        vc = df[var].value_counts()
        order = [o for o in order if o in vc.index]
        fig, ax = plt.subplots(figsize=(5.2, 4))
        bars = ax.bar(range(len(order)), [vc[o] for o in order], color=pal[:len(order)], edgecolor="black", linewidth=.6)
        for b, o in zip(bars, order):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + vc.max() * .01, f"{vc[o]}\n({100 * vc[o] / len(df):.1f}%)", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([short_level(o) for o in order], rotation=45 if var in ("Academic_Level", "Gender", "Institution_Type") else 0, ha="right" if var in ("Academic_Level", "Gender", "Institution_Type") else "center")
        ax.set_ylabel("Number of respondents")
        ax.set_xlabel(lab)
        ax.set_ylim(0, vc.max() * 1.18)
        save(fig, outdir, f"Fig2{tag}_{var}")


def fig_anova(gstats, y, outdir, prefix):
    specs = [("a", "Academic_Level", "Academic level"), ("b", "Institution_Type", "Institution type"),
             ("c", "Region", "Region"), ("d", "Respondent_Type", "Respondent category")]
    ylab = "Green Campus Index, 0–100 (mean, 95% CI)" if y == "GCI" else "Quality of life (mean, 95% CI)"
    pal = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf"]
    for tag, g, lab in specs:
        r, gs = gstats[(y, g)]
        v = "GCI" if y == "GCI" else "S_QL"
        if y == "GCI":     # plot on the 1-5 scale used in the text
            gs = gs.copy()
        fig, ax = plt.subplots(figsize=(5.2, 4))
        gs = gs.reset_index(drop=True)
        ax.plot(range(len(gs)), gs["Mean"], color="lightgrey", zorder=1)
        for i, row in gs.iterrows():
            ax.errorbar(i, row["Mean"], yerr=[[row["Mean"] - row["CI low"]], [row["CI high"] - row["Mean"]]], fmt="o", color=pal[i % 6], capsize=5, ms=7, lw=1.8, zorder=2)
        ax.set_xticks(range(len(gs)))
        ax.set_xticklabels([short_level(c) for c in gs[g]], rotation=45 if g in ("Academic_Level", "Institution_Type") else 0, ha="right" if g in ("Academic_Level", "Institution_Type") else "center", rotation_mode="anchor")
        ax.set_xlim(-.5, len(gs) - .5)
        lo_, hi_ = (gs["CI low"].min(), gs["CI high"].max())
        ax.set_ylim(lo_ - .05 * (hi_ - lo_), hi_ + .22 * (hi_ - lo_))     # headroom for the statistics label
        ax.set_ylabel(ylab)
        ax.set_xlabel(lab)
        ax.text(.03, .97, f"F({r['df1']}, {r['df2']}) = {r['F']:.2f}, p {fmt_p(r['p'])}, η² = {r['eta2']:.3f}",
                transform=ax.transAxes, va="top", fontsize=9, bbox=dict(fc="white", ec="none", alpha=.8))
        save(fig, outdir, f"{prefix}{tag}_{g}")


def fig_corr(r, outdir):
    labs = {**{k: DIMS[k][0] for k in DIMS}, "GCI": "Green Campus Index"}
    names = list(r.index)
    fig, ax = plt.subplots(figsize=(8.8, 7.4))
    im = ax.imshow(r.values.astype(float), cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            v = r.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > .6 else "black")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels([labs[n] for n in names], rotation=45, ha="right")
    ax.set_yticklabels([labs[n] for n in names])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
    cb.set_label("Pearson r")
    save(fig, outdir, "Fig5_correlation_matrix")


def fig_rii(item_rii, dim_rii, outdir):
    g = item_rii[item_rii.Code.isin(GREEN)].sort_values("RII", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.bar(range(len(g)), g["RII"], color=[COLORS[c] for c in g.Code], hatch=None)
    for i, (c, h) in enumerate(zip(g.Code, g["RII"])):
        ax.patches[i].set_hatch(HATCH[c])
        ax.patches[i].set_edgecolor("black")
        ax.patches[i].set_linewidth(.4)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(g["Item"], rotation=90, fontsize=8)
    ax.set_ylim(max(0, g["RII"].min() - .05), g["RII"].max() + .03)
    ax.set_ylabel("Relative Importance Index (RII)")
    from matplotlib.patches import Patch
    ax.legend([Patch(fc=COLORS[k], ec="black", hatch=HATCH[k]) for k in GREEN], [DIMS[k][0] for k in GREEN], ncol=2, fontsize=8, frameon=False)
    save(fig, outdir, "Fig6a_RII_items")
    d = dim_rii[dim_rii.Code.isin(GREEN)].sort_values("RII")
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    bars = ax.barh(range(len(d)), d["RII"], color=[COLORS[c] for c in d.Code], edgecolor="black", linewidth=.5)
    for b, c, v in zip(bars, d.Code, d["RII"]):
        b.set_hatch(HATCH[c])
        ax.text(v + .002, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["Dimension"])
    ax.set_xlim(d["RII"].min() - .04, d["RII"].max() + .03)
    ax.set_xlabel("Relative Importance Index (RII)")
    save(fig, outdir, "Fig6b_RII_dimensions")


def fig_friedman(tab, summ, W, wt, outdir):
    d = tab.sort_values("Mean rank")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    bars = ax.barh(range(len(d)), d["Mean rank"], color=[COLORS[c] for c in d.Code], edgecolor="black", linewidth=.5)
    for b, c, v in zip(bars, d.Code, d["Mean rank"]):
        b.set_hatch(HATCH[c])
        ax.text(v + .03, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["Dimension"])
    ax.set_xlim(d["Mean rank"].min() - .5, d["Mean rank"].max() + .5)
    chi, p = summ.iloc[0, 1], summ.iloc[1, 1]
    ax.set_xlabel(f"Mean rank  (χ²(6) = {chi:.2f}, p {fmt_p(p)}, Kendall's W = {W:.3f})")
    save(fig, outdir, "Fig7a_Friedman_mean_ranks")
    w = wt.sort_values("Friedman-rank weight")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    bars = ax.barh(range(len(w)), w["Friedman-rank weight"], color=[COLORS[c] for c in w.Code], edgecolor="black", linewidth=.5)
    for b, c, v in zip(bars, w.Code, w["Friedman-rank weight"]):
        b.set_hatch(HATCH[c])
        ax.text(v + .001, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6, alpha=.9))
    ax.axvline(1 / 7, color="k", ls="--", lw=1)
    ax.text(1 / 7, len(w) - .35, " equal weight = 0.143", fontsize=8, va="bottom")
    ax.set_yticks(range(len(w)))
    ax.set_yticklabels(w["Dimension"])
    ax.set_xlim(.10, w["Friedman-rank weight"].max() + .02)
    ax.set_xlabel("Weight (sensitivity scheme; main index uses equal weights)")
    save(fig, outdir, "Fig7b_weights_equal_vs_rank")


def fig_gci(g, outdir):
    d = g.sort_values("GCI (0-100)")
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for i, (_, r) in enumerate(d.iterrows()):
        ax.barh(i, r["GCI (0-100)"], color=TYPE_COLORS[r["Institution_Type"]], edgecolor="black", linewidth=.5)
        ax.errorbar(r["GCI (0-100)"], i, xerr=[[r["GCI (0-100)"] - r["CI low"]], [r["CI high"] - r["GCI (0-100)"]]], color="black", capsize=3, lw=1)
        ax.text(r["CI high"] + .6, i, f"{r['GCI (0-100)']:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["Institution_ID"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Green Campus Index (0-100, equal weights; mean and 95% CI)")
    from matplotlib.patches import Patch
    ax.legend([Patch(fc=TYPE_COLORS[t], ec="black") for t in TYPE_ORDER], TYPE_ORDER, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, fontsize=8, frameon=False)
    save(fig, outdir, "Fig8_GCI_by_institution")


def _box(ax, x, y, w, h, text, fc, ec="black", fs=10.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def fig_sem(paths, r2, outdir):
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    ys = {k: 7.6 - i * 1.05 for i, k in enumerate(GREEN)}
    yc, ye, yq = 5.6, 2.6, 4.1
    for k in GREEN:
        _box(ax, 1.3, ys[k], 2.5, .62, DIMS[k][0], "#f4f4f4", COLORS[k])
    _box(ax, 6.6, yc, 2.2, .9, f"Campus Cleanliness\n& Sanitation\nR² = {r2.set_index('Endogenous variable').loc['CS', 'R2']:.2f}", "#efe3df", COLORS["CS"])
    _box(ax, 6.6, ye, 2.2, .9, f"Stakeholder\nEngagement\nR² = {r2.set_index('Endogenous variable').loc['ES', 'R2']:.2f}", "#f3f3d6", COLORS["ES"])
    _box(ax, 10.7, yq, 2.2, .9, f"Quality of Life\nR² = {r2.set_index('Endogenous variable').loc['QL', 'R2']:.2f}", "#e1efe1", "#4d4d4d")
    P = paths.set_index(["Outcome", "Predictor"])
    for tgt, yt in (("CS", yc), ("ES", ye)):
        for j, k in enumerate(GREEN):
            r = P.loc[(tgt, k)]
            sig = r["p"] < .05
            off = (j - 3) * .1
            ax.add_patch(FancyArrowPatch((2.55, ys[k]), (5.5, yt + off), arrowstyle="-|>", mutation_scale=8, lw=1.3 if sig else .8,
                                         color=COLORS[k] if sig else "grey", ls="-" if sig else "--", alpha=.95 if sig else .6))
            ax.text(2.55 + (5.5 - 2.55) * .5, ys[k] + (yt + off - ys[k]) * .5 + .05, f"{r['Std. beta']:.2f}{'' if r['p'] >= .05 else ('***' if r['p'] < .001 else '**' if r['p'] < .01 else '*')}",
                    fontsize=8, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=.4, alpha=.85))
    for src, ys_ in (("CS", yc), ("ES", ye)):
        r = P.loc[("QL", src)]
        sig = r["p"] < .05
        ax.add_patch(FancyArrowPatch((7.7, ys_), (9.6, yq + (.15 if src == "CS" else -.15)), arrowstyle="-|>", mutation_scale=10, lw=1.8 if sig else .9, color="#7a3e9d" if sig else "grey", ls="-" if sig else "--"))
        ax.text(8.65, (ys_ + yq) / 2 + (.25 if src == "CS" else -.25), f"{r['Std. beta']:.2f}{'' if r['p'] >= .05 else ('***' if r['p'] < .001 else '**' if r['p'] < .01 else '*')}",
                fontsize=8, ha="center", bbox=dict(fc="white", ec="none", pad=.5))
    sig_direct = [(k, P.loc[("QL", k)]) for k in GREEN if P.loc[("QL", k)]["p"] < .05]
    txt = "Direct paths from the green dimensions to QoL\n(significant only, standardised β):\n" + "\n".join(
        f"{DIMS[k][0]}: {r['Std. beta']:.2f}{'***' if r['p'] < .001 else '**' if r['p'] < .01 else '*'}" for k, r in sig_direct)
    ax.text(7.6, 0.25, txt, fontsize=9, va="bottom", bbox=dict(fc="white", ec="grey", pad=4))
    ax.text(.1, .05, "Standardised coefficients. Solid = p < .05, dashed grey = n.s.  * p < .05, ** p < .01, *** p < .001",
            fontsize=9, va="bottom")
    save(fig, outdir, "Fig9_path_model")


def fig_mediation(est, ci_r, ci_c, outdir):
    lo, hi = ci_r
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    _box(ax, 1.6, 4, 2.7, 1.1, "Green Campus Index\n(GCI, mean of 7 dimensions)", "#dce9f7", "#1f77b4", 9)
    _box(ax, 6, 6.6, 2.6, .9, "Campus Cleanliness\n& Sanitation", "#efe3df", COLORS["CS"], 9)
    _box(ax, 6, 1.4, 2.6, .9, "Stakeholder\nEngagement", "#f3f3d6", COLORS["ES"], 9)
    _box(ax, 10.4, 4, 2.4, 1.1, "Quality of Life", "#e1efe1", "#4d4d4d", 10)
    def arrow(p0, p1, c, lab, xy):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, lw=2, color=c))
        ax.text(*xy, lab, fontsize=9, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
    star = lambda i: "*" if (lo[i] > 0 or hi[i] < 0) else " (n.s.)"
    arrow((2.95, 4.5), (4.7, 6.3), "#7a3e9d", f"a₁ = {est[0]:.3f}{star(0)}", (3.4, 5.9))
    arrow((2.95, 3.5), (4.7, 1.7), "#17a2a2", f"a₂ = {est[1]:.3f}{star(1)}", (3.4, 2.2))
    arrow((7.3, 6.3), (9.2, 4.5), "#7a3e9d", f"b₁ = {est[2]:.3f}{star(2)}", (8.7, 5.9))
    arrow((7.3, 1.7), (9.2, 3.5), "#17a2a2", f"b₂ = {est[3]:.3f}{star(3)}", (8.7, 2.2))
    arrow((2.95, 4), (9.2, 4), "#ff7f0e", f"direct effect c' = {est[4]:.3f}{star(4)}", (6, 4.25))
    box = (f"Indirect via Cleanliness = {est[5]:.3f} [{lo[5]:.3f}, {hi[5]:.3f}]\n"
           f"Indirect via Engagement = {est[6]:.3f} [{lo[6]:.3f}, {hi[6]:.3f}]\n"
           f"Total indirect = {est[7]:.3f} [{lo[7]:.3f}, {hi[7]:.3f}]\n"
           f"Total effect c = {est[8]:.3f} [{lo[8]:.3f}, {hi[8]:.3f}]\n"
           f"Institution-cluster bootstrap CI, total indirect: [{ci_c[0][7]:.3f}, {ci_c[1][7]:.3f}]\n"
           "* 95% respondent-level bootstrap CI excludes 0")
    ax.text(.2, .1, box, fontsize=8, va="bottom", bbox=dict(fc="white", ec="grey", pad=4))
    save(fig, outdir, "Fig10_mediation")


# =====================================================================================
# main
# =====================================================================================
def autowidth(ws):
    for col in ws.columns:
        w = max((len(str(c.value)) for c in col if c.value is not None), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", nargs="?", default="data.xlsx", help="survey workbook (default: dataset.xlsx)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--boot", type=int, default=5000, help="respondent-level bootstrap resamples")
    ap.add_argument("--cboot", type=int, default=2000, help="institution-cluster bootstrap resamples")
    ap.add_argument("--cfa", action="store_true", help="also fit the latent measurement model (slow, listwise)")
    try:
        import semopy  # noqa: F401  (needed by the path model, which always runs)
    except ImportError:
        sys.exit("semopy is required: pip install semopy statsmodels openpyxl")
    a, _unknown = ap.parse_known_args()      # parse_known_args: ignores extra flags injected by IDEs such as Spyder
    path = a.xlsx
    if not os.path.isfile(path):             # also look next to the script
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.basename(path))
        if os.path.isfile(alt):
            path = alt
        else:
            sys.exit(f"Data file not found: {a.xlsx}\nPass the path as the first argument or place dataset.xlsx next to the script.")
    out = a.out
    os.makedirs(out, exist_ok=True)

    df = load(path)
    t2, inst, demo, miss = sample_tables(df)
    meas, loads, H, FL, C = measurement(df)
    item_rii, dim_rii, grp_rii = rii_tables(df)
    fr_tab, fr_sum, fr_ph, fr_res, W, Nf = friedman_block(df)
    r, p, n, sp = corr_block(df)
    anova, gstats, tukey = group_tests(df)
    icc = icc_table(df)
    reg, regfit, reg_ctrl, reg_biv, ols_model = regression_block(df)
    paths, r2, n_sem = sem_block(df)
    med, med_std, est, ci_r, ci_c = mediation_block(df, a.boot, a.cboot)
    gci, sens, rho, wt, gci_anova = gci_block(df, fr_tab)
    cfa = optional_cfa(df, out) if a.cfa else None
    s_drop, s_rel, s_reg, s_fit, s_biv, s_med = sensitivity_block(df, loads, a.boot, a.cboot)
    s_cmp = reg[["Predictor", "B", "p (cluster-robust)"]].merge(
        s_reg[["Predictor", "B", "p (cluster-robust)"]], on="Predictor", suffixes=(" (full scales)", " (weak items removed)"))

    desc = pd.DataFrame({"Code": list(DIMS), "Construct": [DIMS[k][0] for k in DIMS],
                         "n": [df["S_" + k].notna().sum() for k in DIMS],
                         "Mean": [df["S_" + k].mean() for k in DIMS], "SD": [df["S_" + k].std() for k in DIMS],
                         "Median": [df["S_" + k].median() for k in DIMS]})
    desc.loc[len(desc)] = ["GCI", "Green Campus Index (1-5)", df.GCI15.notna().sum(), df.GCI15.mean(), df.GCI15.std(), df.GCI15.median()]
    desc.loc[len(desc)] = ["GCI100", "Green Campus Index (0-100)", df.GCI.notna().sum(), df.GCI.mean(), df.GCI.std(), df.GCI.median()]

    gs_all = []
    for (y, g), (rr, gs) in gstats.items():
        t = gs.copy()
        t.insert(0, "Factor", g)
        t.insert(0, "Outcome", "GCI" if y == "GCI" else "QoL")
        t = t.rename(columns={g: "Group"})
        gs_all.append(t)
    gs_all = pd.concat(gs_all, ignore_index=True)

    sheets = {
        "Table2_dataset": t2, "Institutions": inst, "Demographics": demo, "Missing_items": miss,
        "Descriptives": desc, "Reliability_validity": meas, "Item_loadings": loads,
        "HTMT": H.round(3).reset_index().rename(columns={"index": "Code"}),
        "Fornell_Larcker": FL.round(3).reset_index().rename(columns={"index": "Code"}),
        "RII_items": item_rii, "RII_dimensions": dim_rii, "RII_by_group": grp_rii,
        "Friedman_ranks": fr_tab, "Friedman_summary": fr_sum, "Friedman_posthoc": fr_ph,
        "Corr_pearson_r": r.round(3).reset_index().rename(columns={"index": "Var"}),
        "Corr_pearson_p": p.round(4).reset_index().rename(columns={"index": "Var"}),
        "Corr_spearman": sp.round(3).reset_index().rename(columns={"index": "Var"}),
        "ANOVA": anova, "ANOVA_group_means": gs_all, "Tukey_posthoc": tukey, "ICC": icc,
        "Regression_QoL": reg, "Regression_fit": regfit, "Regression_controls": reg_ctrl, "GCI_to_QoL": reg_biv,
        "Path_model": paths, "Path_R2": r2, "Mediation": med, "Mediation_std": med_std,
        "GCI_by_institution": gci, "GCI_sensitivity": sens, "GCI_rank_corr": rho, "Index_weights": wt,
    }
    sheets.update({"Sens_dropped_items": s_drop, "Sens_reliability": s_rel, "Sens_regression": s_cmp,
                   "Sens_fit": s_fit, "Sens_GCI_to_QoL": s_biv, "Sens_mediation": s_med})
    if cfa is not None:
        sheets["CFA_fit"] = cfa
    with pd.ExcelWriter(os.path.join(out, "results_tables.xlsx"), engine="openpyxl") as xw:
        for name, t in sheets.items():
            t.to_excel(xw, sheet_name=name[:31], index=False)
        for ws in xw.book.worksheets:
            autowidth(ws)
            for c in ws[1]:
                c.font = c.font.copy(bold=True)

    fig_demographics(df, out)
    fig_anova(gstats, "GCI", out, "Fig3")
    fig_anova(gstats, "S_QL", out, "Fig4")
    fig_corr(r, out)
    fig_rii(item_rii, dim_rii, out)
    fig_friedman(fr_tab, fr_sum, W, wt, out)
    fig_gci(gci, out)
    fig_sem(paths, r2, out)
    fig_mediation(est, ci_r, ci_c, out)

    # ----- plain-text summary of the key numbers
    top = fr_tab.sort_values("Mean rank", ascending=False)
    lines = [
        f"N = {len(df)} ({(df.Respondent_Type == 'Student').sum()} students, {(df.Respondent_Type == 'Faculty').sum()} faculty); {df.Institution_ID.nunique()} institutions",
        f"Construct alpha range: {meas['Cronbach alpha'].min():.2f}-{meas['Cronbach alpha'].max():.2f}; CR {meas['CR'].min():.2f}-{meas['CR'].max():.2f}; AVE {meas['AVE'].min():.2f}-{meas['AVE'].max():.2f}; max HTMT {np.nanmax(H.values):.2f}",
        f"RII (7 green dims): " + ", ".join(f"{r_['Dimension']} {r_['RII']:.3f}" for _, r_ in dim_rii[dim_rii.Code.isin(GREEN)].sort_values('RII', ascending=False).iterrows()),
        f"Friedman chi2(6) = {fr_sum.iloc[0, 1]:.2f}, p {fmt_p(fr_sum.iloc[1, 1])}, N = {Nf}, Kendall W = {W:.3f}; highest mean rank: {top.iloc[0]['Dimension']} ({top.iloc[0]['Mean rank']:.2f})",
        f"GCI (0-100) mean = {df.GCI.mean():.1f}; institutions {gci['GCI (0-100)'].min():.1f}-{gci['GCI (0-100)'].max():.1f}; ANOVA across institutions F = {gci_anova[0]:.2f}, p {fmt_p(gci_anova[1])}",
        f"GCI-QoL r = {r.loc['GCI', 'QL']:.2f}",
        f"Regression (9 predictors): R2 = {regfit.iloc[1, 1]:.3f}, adj R2 = {regfit.iloc[2, 1]:.3f}, n = {regfit.iloc[0, 1]}",
        "Significant predictors (cluster-robust p < .05): " + ", ".join(reg.loc[(reg['p (cluster-robust)'] < .05) & (reg.Predictor != 'Intercept'), 'Predictor']),
        "Mediation: " + "; ".join(f"{m_['Effect']} = {m_['Estimate (unstandardised)']:.3f} {m_.iloc[2]}" for _, m_ in med.iterrows()),
        "ICC(1): " + "; ".join(f"{r_['Variable']} {r_['ICC(1) (institution)']:.3f}" for _, r_ in icc.iterrows()),
    ]
    with open(os.path.join(out, "results_summary.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nTables  -> {os.path.join(out, 'results_tables.xlsx')}\nFigures -> {os.path.join(out, 'figures')}")


if __name__ == "__main__":
    main()