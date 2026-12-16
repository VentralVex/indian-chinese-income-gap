"""Indian- vs Chinese-American income gap, 2024 ACS (IPUMS extract usa_00008).

Run from the project folder:  python3 analysis.py
Outputs: Data/acs2024_chinese_indian_clean.csv.gz, Figures/*.png
"""
import itertools
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.stats import gaussian_kde, norm

FIG = "Figures/"
NA_INC = 9999999
GROUPS = ["Indian", "Chinese"]
COLORS = {"Indian": "#E07B39", "Chinese": "#3A6EA5", "All": "#9A9A9A"}
EDU_CATS = ["No high school", "High school", "Some college", "College", "Grad school"]

# Broadest IPUMS 2022 industry sectors (usa.ipums.org/usa/volii/ind2022.shtml): (low, high, label)
SECTORS = [
    (170, 490, "Agriculture, forestry, fishing & mining"),
    (570, 690, "Transportation, warehousing & utilities"),
    (770, 770, "Construction"),
    (1070, 3990, "Manufacturing"),
    (4070, 4590, "Wholesale trade"),
    (4670, 5791, "Retail trade"),
    (6070, 6390, "Transportation, warehousing & utilities"),
    (6471, 6781, "Information"),
    (6871, 7190, "Finance, insurance & real estate"),
    (7270, 7790, "Professional, management & admin. services"),
    (7860, 8470, "Education, health care & social assistance"),
    (8561, 8690, "Arts, entertainment, accommodation & food"),
    (8770, 9290, "Other services (except public admin.)"),
    (9370, 9590, "Public administration"),
    (9670, 9870, "Military"),
]


def sector(ind):
    out = pd.Series(np.nan, index=ind.index, dtype=object)
    for lo, hi, lab in SECTORS:
        out[(ind >= lo) & (ind <= hi)] = lab
    return out


# EDUC general codes -> years of schooling. Grade g = g+1 years (grade 9 -> 10), so grade 12 = 13,
# each college year adds 1, and 5+ years of college = 18. Bracketed codes use the midpoint.
YEARS = {0: 0, 1: 3, 2: 7.5, 3: 10, 4: 11, 5: 12, 6: 13, 7: 14, 8: 15, 9: 16, 10: 17, 11: 18}
EDU_CAT = {**{k: "No high school" for k in range(6)}, 6: "High school", 7: "Some college",
           8: "Some college", 9: "Some college", 10: "College", 11: "Grad school"}


# ---------------------------------------------------------------- helpers
def wmean_se(y, w, g):
    """Weighted mean with PUMA-clustered linearization SE."""
    m = ~np.isnan(y)
    y, w, g = y[m], w[m], g[m]
    W = w.sum()
    mu = (w * y).sum() / W
    s = pd.Series(w * (y - mu) / W).groupby(g).sum().to_numpy()
    G = len(s)
    return mu, np.sqrt(G / (G - 1) * (s ** 2).sum()), m.sum()


def wmedian(y, w):
    o = np.argsort(y)
    c = np.cumsum(w[o])
    return y[o][np.searchsorted(c, 0.5 * c[-1])]


def demean(M, fes, w, tol=1e-9, maxit=1000):
    """Weighted within-transformation for several fixed effects (alternating projections)."""
    M = M.astype(float).copy()
    if not fes:
        return M
    ws = [np.bincount(f, w) for f in fes]
    for _ in range(maxit):
        old = M.copy()
        for f, wf in zip(fes, ws):
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(f, w * M[:, j]) / wf)[f]
        if np.abs(M - old).max() < tol * (1 + np.abs(old).max()):
            break
    return M


def reg(d, y, xcols, fe_cols):
    """WLS (PERWT) with absorbed FEs, SEs clustered by PUMA (STRATA)."""
    w = d.PERWT.to_numpy()
    fes = [pd.factorize(d[c])[0] for c in fe_cols]
    M = demean(d[[y] + xcols].to_numpy(), fes, w)
    Y, X = M[:, 0], M[:, 1:]
    if not fes:
        X = sm.add_constant(X)
    res = sm.WLS(Y, X, weights=w).fit(cov_type="cluster", cov_kwds={"groups": d.puma.to_numpy()})
    names = (["const"] if not fes else []) + xcols
    yv = d[y].to_numpy()
    r2 = 1 - (w * res.resid ** 2).sum() / (w * (yv - np.average(yv, weights=w)) ** 2).sum()
    return pd.Series(res.params, names), pd.Series(res.bse, names), pd.Series(res.pvalues, names), len(d), r2


def note(fig, text, width=120):
    fig.text(0.01, -0.01, "Notes: " + textwrap.fill(text, width), ha="left", va="top", fontsize=8.5)


def save(fig, name, text, width=120):
    note(fig, text, width)
    fig.savefig(FIG + name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def table_png(df, name, title, text, col_w=None):
    nr, nc = df.shape
    fig, ax = plt.subplots(figsize=(col_w or 2.6 + 1.8 * nc, 0.3 * (nr + 1)))
    ax.axis("off")
    labels = [r if r == r.strip() else "" for r in df.index]  # padded keys = SE rows, shown blank
    cells = [[lab] + list(row) for lab, row in zip(labels, df.values)]
    widths = [max(len(s) for s in labels) + 2] + \
             [max(12, len(c) + 2, *(len(str(v)) + 2 for v in df[c])) for c in df.columns]
    widths = [x / sum(widths) for x in widths]
    t = ax.table(cellText=cells, colLabels=[""] + list(df.columns), cellLoc="center",
                 colWidths=widths, bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#BBBBBB")
        cell.visible_edges = "B" if r in (0, nr) else ""
        if r == 0:
            cell.set_text_props(weight="bold")
        if c == 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.01
    ax.set_title(title, weight="bold", fontsize=12)
    save(fig, name, text, width=int(14 * fig.get_figwidth()))


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


# ---------------------------------------------------------------- load & clean
raw = pd.read_csv("Data/usa_00008.csv.gz")
raw["puma"] = raw.STRATA  # PUMA codes repeat across states; STRATA = PUMA*100 + state FIPS is unique
raw["group"] = np.select([raw.RACED == 610, raw.RACED.isin([400, 410, 420])], GROUPS, default="Other")
raw["sector"] = sector(raw.IND)
raw["us_born"] = raw.BPL.between(1, 120).astype(float)  # 50 states + DC + US territories/possessions

# Summary-table columns: (label, group, US-born only?)
SUM_COLS = [(f"{g}-Americans", g, False) for g in GROUPS] + \
           [(f"American-born {g}-Americans", g, True) for g in GROUPS]
# Population share uses everyone in the census, before any drops
pop_share = {lab: wmean_se(((raw.group == g) & ((raw.us_born == 1) if ub else True)).to_numpy(float),
                           raw.PERWT.to_numpy(), raw.puma.to_numpy())
             for lab, g, ub in SUM_COLS}

# All-American employed individual incomes (for the triple bar chart)
all_emp = raw[(raw.EMPSTAT == 1) & (raw.INCTOT != NA_INC) & raw.sector.notna()]

d = raw[raw.group != "Other"].copy()
flow = []
start = d.group.value_counts()
step1 = d[d.HHINCOME != NA_INC]
step2 = step1[step1.EMPSTAT != 0]
for g in GROUPS:
    n0, n1, n2 = start[g], (step1.group == g).sum(), (step2.group == g).sum()
    flow.append({"Group": g, "Raw": n0,
                 "HHINCOME N/A (group quarters)": f"{n0 - n1:,} ({100 * (n0 - n1) / n0:.1f}%)",
                 "EMPSTAT N/A (under 16)": f"{n1 - n2:,} ({100 * (n1 - n2) / n0:.1f}%)",
                 "Total dropped": f"{n0 - n2:,} ({100 * (n0 - n2) / n0:.1f}%)", "Analysis sample": n2})
flow = pd.DataFrame(flow).set_index("Group")
flow[["Raw", "Analysis sample"]] = flow[["Raw", "Analysis sample"]].map("{:,}".format)
print(flow.to_string())

# Derived variables built on everyone with valid HHINCOME (all ages); `d` (age 16+) is the main sample,
# `full` is used for the household-income decomposition, which keeps under-16s.
d = step1.copy()
d["indian"] = (d.group == "Indian").astype(float)
d["female"] = (d.SEX == 2).astype(float)
d["employed"] = (d.EMPSTAT == 1).astype(float)
d["in_lf"] = d.EMPSTAT.isin([1, 2]).astype(float)
d["in_lf_female"] = d.in_lf.where(d.female == 1)  # NaN for men -> mean over women only
d["yrs_school"] = d.EDUC.map(YEARS)
d["edu_cat"] = d.EDUC.map(EDU_CAT)
for c in EDU_CATS:
    d["edu_" + c] = (d.edu_cat == c).astype(float)
d["hh_inc"] = d.HHINCOME.astype(float)
# Individual income only for the employed
d["ind_inc"] = np.where((d.EMPSTAT == 1) & (d.INCTOT != NA_INC), d.INCTOT, np.nan)
# Industry FE: detailed IND code; IND 0 / 9920 (no work in last 5 yrs) pooled into one category
d["ind_fe"] = d.IND.where(~d.IND.isin([0, 9920]), 0)
# Household / family size FEs: sizes above 10 pooled into one "11+" group
d["numprec_fe"] = d.NUMPREC.clip(upper=11)
d["famsize_fe"] = d.FAMSIZE.clip(upper=11)
# Citizenship shares use all observations as the denominator; the four CITIZEN categories sum to 100%
d["cit_na"] = (d.CITIZEN == 0).astype(float)        # N/A = born in the US
d["cit_abroad"] = (d.CITIZEN == 1).astype(float)    # born abroad of American parents
d["naturalized"] = (d.CITIZEN == 2).astype(float)
d["noncitizen"] = (d.CITIZEN == 3).astype(float)
assert d[["hh_inc", "female", "yrs_school", "edu_cat", "puma", "PERWT"]].notna().all().all()
d.to_csv("Data/acs2024_chinese_indian_clean.csv.gz", index=False)  # includes under-16s; filter EMPSTAT != 0 for main sample
full = d
d = full[full.EMPSTAT != 0].copy()

table_png(flow, "table0_sample_flow.png", "Sample construction",
          "Chinese = RACED 400 (Chinese), 410 (Taiwanese), 420 (Chinese and Taiwanese); Indian = RACED 610 "
          "(Asian Indian), 2024 ACS 1-year. Observations dropped if HHINCOME is not applicable (people living "
          "in group quarters) or EMPSTAT is not applicable (under age 16). Percentages are of the raw group "
          "count. Individual income is further restricted to employed people (not a drop). Exception: the "
          "household-income column of the decomposition keeps under-16s (drops only HHINCOME N/A).", col_w=13)

# ---------------------------------------------------------------- summary statistics
rows = [("Proportion of population (%)", None, 100),
        ("Household income ($)", "hh_inc", 1), ("Individual income, employed ($)", "ind_inc", 1),
        ("Female (%)", "female", 100), ("Employment rate (%)", "employed", 100),
        ("Labor force participation rate (%)", "in_lf", 100),
        ("Female labor force participation rate (%)", "in_lf_female", 100),
        ("Persons in household (NUMPREC)", "NUMPREC", 1), ("Family size (FAMSIZE)", "FAMSIZE", 1),
        ("Years of schooling", "yrs_school", 1)] + \
       [(f"Highest education: {c} (%)", "edu_" + c, 100) for c in EDU_CATS] + \
       [("Born in the US (%)", "us_born", 100),
        ("Citizen, N/A - born in US (%)", "cit_na", 100),
        ("Citizen, born abroad of US parents (%)", "cit_abroad", 100),
        ("Naturalized citizen (%)", "naturalized", 100),
        ("Not a citizen (%)", "noncitizen", 100)]
tab = {}
for name, g, ub in SUM_COLS:
    s = d[(d.group == g) & ((d.us_born == 1) if ub else True)]
    col = []
    for lab, v, k in rows:
        mu, se, _ = pop_share[name] if v is None else wmean_se(s[v].to_numpy(), s.PERWT.to_numpy(), s.puma.to_numpy())
        fmt = "{:,.0f}" if k == 1 and mu > 1000 else "{:,.2f}"
        col += [fmt.format(mu * k), "(" + fmt.format(se * k) + ")"]
    col.append(f"{len(s):,}")
    tab[name] = col
idx = [x for lab, _, _ in rows for x in (lab, " " * len(lab))] + ["Observations"]
tab = pd.DataFrame(tab, index=idx)
table_png(tab, "table1_summary_stats.png", "Summary statistics, 2024 ACS",
          "Survey-weighted (PERWT) means; standard errors clustered by PUMA (STRATA, unique PUMA x state) in "
          "parentheses. Proportion of population is the weighted share of the full 2024 ACS population (all "
          "ages, before drops). Other rows use the analysis sample (age 16+, not in group quarters). Individual "
          "income (INCTOT) is for employed people only. Employment rate = employed / population 16+; labor "
          "force participation = (employed + unemployed) / population 16+; female LFP uses women 16+ only. Years of schooling from EDUC: grade "
          "g = g+1 years, 1 year college = 14, ..., 5+ years college = 18; bracketed codes at midpoints "
          "(nursery-grade 4 = 3, grades 5-8 = 7.5). Some college includes associate's degrees; grad school = "
          "5+ years of college. Born in the US = BPL 1-120 (50 states, DC, and US territories). Citizenship "
          "shares use all observations as the denominator and sum to 100%: CITIZEN 0 = N/A (born in the US), "
          "1 = born abroad of American parents, 2 = naturalized, 3 = not a citizen. American-born columns restrict to BPL 1-120; their proportion of "
          "population is the share of the full US population. Observations = unweighted analysis-sample count.",
          col_w=16)

# ---------------------------------------------------------------- pie charts
emp = d[d.employed == 1]


def pie(g):
    s = emp[(emp.group == g) & emp.sector.notna()]
    sh = s.groupby("sector").PERWT.sum().sort_values(ascending=False)
    sh = sh / sh.sum()
    fig, ax = plt.subplots(figsize=(10, 7.5))
    cmap = plt.get_cmap("tab20")
    wedges, _ = ax.pie(sh, startangle=90, counterclock=False, colors=[cmap(i) for i in range(len(sh))],
                       wedgeprops=dict(edgecolor="white", linewidth=1))
    # outside labels with leader lines, nudged apart so small slices don't overlap
    pts = []
    for wdg, (lab, v) in zip(wedges, sh.items()):
        a = np.deg2rad((wdg.theta1 + wdg.theta2) / 2)
        pts.append([np.cos(a), np.sin(a), f"{lab}  {100 * v:.1f}%"])
    for side in (1, -1):
        p = sorted([q for q in pts if np.sign(q[0]) == side or (q[0] == 0 and side == 1)], key=lambda q: -q[1])
        ys = [1.2 * q[1] for q in p]
        if len(p) > 1 and min(a - b for a, b in zip(ys, ys[1:])) < 0.14:  # crowded: spread evenly, keep order
            ys = np.linspace(1.25, min(ys[-1], 1.25 - 0.14 * (len(p) - 1)), len(p))
        for (x, y, txt), ly in zip(p, ys):
            ax.annotate(txt, xy=(x, y), xytext=(1.3 * side, ly), ha="left" if side > 0 else "right",
                        va="center", fontsize=9,
                        arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7, shrinkA=2, shrinkB=0))
    ax.set_title(f"{g}-Americans: employment by industry sector", weight="bold")
    ax.set_aspect("equal")
    save(fig, f"fig1_pie_{g.lower()}.png",
         f"Survey-weighted (PERWT) shares of employed {g}-Americans (analysis sample, age 16+) by broadest "
         f"IPUMS 2022 industry sector (IND), N = {len(s):,}. Slices ordered from largest to smallest, clockwise "
         "from 12 o'clock. Sector names abbreviated from IPUMS titles.")


for g in GROUPS:
    pie(g)

# ---------------------------------------------------------------- kernel densities
KDE = [("hh_inc", "household", d, None, ""), ("ind_inc", "individual", emp, None, ""),
       ("ind_inc", "individual", emp, 0, "men"), ("ind_inc", "individual", emp, 1, "women")]
by_sex = []
for v, lab, sub, sex, who_sex in KDE:
    fig, ax = plt.subplots(figsize=(8, 5))
    ns = []
    for g in GROUPS:
        s = sub[(sub.group == g) & (sub[v] > 0) & ((sub.female == sex) if sex is not None else True)]
        y, w = s[v].to_numpy(), s.PERWT.to_numpy()
        x = np.log(y)
        grid = np.linspace(np.percentile(x, 0.2), x.max(), 400)
        mean, med = np.average(y, weights=w), wmedian(y, w)
        ax.plot(grid, gaussian_kde(x, weights=w)(grid), color=COLORS[g], lw=2,
                label=f"{g}-American {who_sex or 's'}".replace(" s", "s") + f"\nmean \\${mean:,.0f}; median \\${med:,.0f}")
        ax.axvline(np.log(med), color=COLORS[g], ls=":", lw=1.2)
        ns.append(f"{g} N = {len(s):,}")
    ax.set_xlabel(f"Log {lab} income")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Distribution of log {lab} income" + (f", {who_sex}" if who_sex else ""), weight="bold")
    who = ("analysis sample (age 16+, not in group quarters)" if v == "hh_inc"
           else f"employed {who_sex or 'people'} in the analysis sample")
    args = (fig, f"fig2_kdensity_log_{lab}_income{'_' + who_sex if who_sex else ''}.png",
            f"Gaussian kernel density (Scott bandwidth) of log {lab} income, weighted by PERWT; {who}. "
            f"Non-positive incomes excluded. Legend shows PERWT-weighted mean and median income in dollars over the "
            f"plotted sample; dotted vertical lines mark log medians."
            + (" Men and women panels share axis scales." if who_sex else "") + f" {'; '.join(ns)}.")
    if who_sex:
        by_sex.append((ax, args))
    else:
        save(*args, width=100)
# Men/women panels: common x and y limits so they compare directly
xs = [a.get_xlim() for a, _ in by_sex]
ys = [a.get_ylim() for a, _ in by_sex]
for a, args in by_sex:
    a.set_xlim(min(x[0] for x in xs), max(x[1] for x in xs))
    a.set_ylim(min(y[0] for y in ys), max(y[1] for y in ys))
    save(*args, width=100)

for v, lab in [("FAMSIZE", "family size"), ("NUMPREC", "number of persons in household")]:
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(1, 12)  # 1..10 plus pooled 11+
    for i, g in enumerate(GROUPS):
        s = d[d.group == g]
        sh = s.groupby(s[v].clip(upper=11)).PERWT.sum().reindex(x, fill_value=0)
        ax.bar(x + (i - 0.5) * 0.4, 100 * sh / sh.sum(), width=0.4, color=COLORS[g],
               label=f"{g}-Americans (mean {np.average(s[v], weights=s.PERWT):.2f})")
    ax.set_xlabel(lab.capitalize())
    ax.set_ylabel("Percent of persons")
    ax.set_xticks(x, [str(k) for k in range(1, 11)] + ["11+"])
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Distribution of {lab}", weight="bold")
    save(fig, f"fig2_hist_{v.lower()}.png",
         f"PERWT-weighted percent of persons in the analysis sample (age 16+, not in group quarters) at each "
         f"value of {v}; person-weighted, so larger households count once per member. Values above 10 pooled "
         f"into 11+ (max {v} in sample = {d[v].max()}). Means use unpooled values.", width=100)

# ---------------------------------------------------------------- PUMA-level difference histograms
def puma_stat(sub, v, fn):
    out = {}
    for g in GROUPS:
        s = sub[sub.group == g].dropna(subset=[v])
        out[g] = s.groupby("puma").apply(lambda x: fn(x[v].to_numpy(), x.PERWT.to_numpy()), include_groups=False)
    return (out["Indian"] - out["Chinese"]).dropna()


wmean = lambda y, w: np.average(y, weights=w)
for stat, fn in [("mean", wmean), ("median", wmedian)]:
    for v, lab, sub in [("hh_inc", "household", d), ("ind_inc", "individual", emp)]:
        diff = puma_stat(sub, v, fn) / 1000
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(diff, bins=60, color="#5B7FA6", edgecolor="white")
        ax.axvline(0, color="black", lw=0.8)
        ax.axvline(diff.median(), color="#E07B39", lw=1.5, ls="--", label=f"Median across PUMAs: {diff.median():,.1f}k")
        ax.set_xlabel(f"Indian − Chinese {stat} {lab} income ($ thousands)")
        ax.set_ylabel("Number of PUMAs")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"PUMA-level gap in {stat} {lab} income", weight="bold")
        who = "analysis sample" if v == "hh_inc" else "employed people in the analysis sample"
        save(fig, f"fig3_hist_{stat}_{lab}_income_diff.png",
             f"Each observation is a PUMA (STRATA) with at least one Indian- and one Chinese-American in the "
             f"{who}; N = {len(diff):,} PUMAs. Difference = PERWT-weighted {stat} for Indian-Americans minus that "
             f"for Chinese-Americans. Many PUMAs have very few observations of one group, so tails are noisy.",
             width=100)

# ---------------------------------------------------------------- triple bar chart
med = pd.DataFrame({
    "All": all_emp.groupby("sector").apply(lambda x: wmedian(x.INCTOT.to_numpy(), x.PERWT.to_numpy()), include_groups=False),
    **{g: emp[emp.group == g].dropna(subset=["sector", "ind_inc"]).groupby("sector")
          .apply(lambda x: wmedian(x.ind_inc.to_numpy(), x.PERWT.to_numpy()), include_groups=False) for g in GROUPS},
}).sort_values("All", ascending=True) / 1000  # ascending -> largest at top of barh
fig, ax = plt.subplots(figsize=(10, 9))
y = np.arange(len(med))
h = 0.27
for i, (c, lab) in enumerate([("All", "All Americans"), ("Indian", "Indian-Americans"), ("Chinese", "Chinese-Americans")]):
    ax.barh(y + (1 - i) * h, med[c], height=h, color=COLORS[c], label=lab)
ax.set_yticks(y, med.index)
ax.set_xlabel("Median individual income ($ thousands)")
ax.legend(frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Median individual income by industry sector", weight="bold")
small = emp.groupby(["sector", "group"]).size().unstack()
thin = [f"{s} ({g}: {int(n)})" for s, r in small.iterrows() for g, n in r.items() if n < 100]
save(fig, "fig4_median_income_by_industry.png",
     "PERWT-weighted median individual income (INCTOT) of employed people by broadest IPUMS 2022 industry "
     "sector. 'All Americans' uses every employed person in the 2024 ACS; Indian/Chinese bars use the "
     "analysis sample. Sectors sorted by the all-American median, highest at top."
     + (f" Cells with fewer than 100 observations: {'; '.join(thin)}." if thin else ""))

# ---------------------------------------------------------------- regressions
for df_ in (d, full):
    df_["indian_female"] = df_.indian * df_.female
X = ["indian", "female", "indian_female", "us_born"] + ["edu_" + c for c in EDU_CATS[1:]]
XLAB = {"indian": "Indian-American", "female": "Female", "indian_female": "Indian-American x Female",
        "us_born": "Born in the US",
        **{"edu_" + c: c for c in EDU_CATS[1:]}, "const": "Constant"}
def make_tables(d, full, tag="", title_sfx="", note_sfx=""):
    """Regression table (table 2) and decomposition table (table 3) for one sample."""
    hh, ii = d, d.dropna(subset=["ind_inc"])
    specs = [("hh_inc", hh, []), ("ind_inc", ii, []), ("hh_inc", hh, ["ind_fe"]), ("ind_inc", ii, ["ind_fe"]),
             ("hh_inc", hh, ["ind_fe", "puma"]), ("ind_inc", ii, ["ind_fe", "puma"]),
             ("hh_inc", hh, ["ind_fe", "puma", "numprec_fe"]), ("hh_inc", hh, ["ind_fe", "puma", "famsize_fe"])]
    cols = {}
    for k, (y, sub, fe) in enumerate(specs, 1):
        b, se, p, n, r2 = reg(sub, y, X, fe)
        c = {}
        for v in X + ["const"]:
            if v in b:
                c[XLAB[v]] = f"{b[v]:,.0f}{stars(p[v])}"
                c[XLAB[v] + " "] = f"({se[v]:,.0f})"
            else:
                c[XLAB[v]], c[XLAB[v] + " "] = "", ""
        c.update({"Dependent variable": "Household" if y == "hh_inc" else "Individual",
                  "Industry FE": "Yes" if "ind_fe" in fe else "No", "PUMA FE": "Yes" if "puma" in fe else "No",
                  "Household size (NUMPREC) FE": "Yes" if "numprec_fe" in fe else "No",
                  "Family size (FAMSIZE) FE": "Yes" if "famsize_fe" in fe else "No",
                  "Observations": f"{n:,}", "R-squared": f"{r2:.3f}"})
        cols[f"({k})"] = c
    rt = pd.DataFrame(cols)
    table_png(rt, f"table2_regressions{tag}.png", "Income regressions, Indian- and Chinese-Americans" + title_sfx,
              "WLS weighted by PERWT; standard errors clustered by PUMA (STRATA) in parentheses. *** p<0.01, "
              "** p<0.05, * p<0.1. Sample: Indian- and Chinese-Americans age 16+ not in group quarters, including "
              "the unemployed and those not in the labor force; individual-income columns restricted to the "
              "employed. Indian-American = gap for men; Indian-American + interaction = gap for women. Constant "
              "shown only without fixed effects (with FEs it is absorbed into the category intercepts). Dependent variables in dollars (HHINCOME, INCTOT). "
              "Omitted categories: Chinese-American, male, foreign-born, no high school. Born in the US = BPL 1-120. "
              "Industry FE use detailed IND codes, "
              "with no-work-in-5-years (IND 0/9920) as its own category. Columns (7)-(8) add to column (5) "
              "fixed effects for number of persons in the household (NUMPREC) or in the person's family (FAMSIZE), "
              "one category per size 1-10 and one for 11+. Fixed effects absorbed by weighted "
              "within-transformation." + note_sfx, col_w=14)

    # ---------------------------------------------------------------- decomposition
    CTRL = {"Education": "edu_cat", "Sex": "female", "Industry": "ind_fe", "PUMA": "puma", "US-born": "us_born"}
    combos = [c for r in (1, 2, 3) for c in itertools.combinations(CTRL, r)]
    hh_dec = full  # household-income decomposition keeps everyone with valid HHINCOME, incl. under-16s
    raw_gap = {y: reg(sub, y, ["indian"], [])[0]["indian"] for y, sub in [("hh_inc", hh_dec), ("ind_inc", ii)]}
    dec = {}
    for combo in combos:
        row = {}
        for y, sub, lab in [("hh_inc", hh_dec, "Household income"), ("ind_inc", ii, "Individual income")]:
            b = reg(sub, y, ["indian"], [CTRL[c] for c in combo])[0]["indian"]
            row[lab] = f"{100 * (raw_gap[y] - b) / raw_gap[y]:.1f}%"
        dec[" + ".join(combo)] = row
    dec = pd.DataFrame(dec).T
    dec.loc["Raw gap (Indian − Chinese)"] = [f"${raw_gap['hh_inc']:,.0f}", f"${raw_gap['ind_inc']:,.0f}"]
    dec.loc["Observations"] = [f"{len(hh_dec):,}", f"{len(ii):,}"]
    table_png(dec, f"table3_decomposition{tag}.png", "Share of the Indian–Chinese income gap explained" + title_sfx,
              "Oaxaca-Blinder twofold decomposition with pooled coefficients and a group indicator (Fortin 2008): "
              "% explained = (raw gap − adjusted gap) / raw gap, where the raw gap is the PERWT-weighted "
              "Indian-minus-Chinese mean difference and the adjusted gap is the Indian coefficient after "
              "controlling for the listed variables as full sets of category dummies (education: 5 categories; sex; "
              "detailed IND industry; PUMA; US-born = BPL 1-120). All 1-, 2- and 3-variable combinations are shown. Negative values mean the controls widen the gap; values above 100% mean the adjusted gap reverses sign. Household income "
              "column uses all persons not in group quarters, including under-16s and people not in the labor "
              "force (under-16s mostly fall in the no-high-school and no-industry categories). Individual income "
              "column uses employed people only. All pair and triple combinations are estimable (no empty cells)." + note_sfx,
              col_w=8)
    return rt, dec, ii


rt, dec, ii = make_tables(d, full)
# Robustness: Chinese = RACED 400 only (drop Taiwanese 410 and Chinese-and-Taiwanese 420)
no_tw = lambda x: x[~x.RACED.isin([410, 420])]
rt_ntw, dec_ntw, _ = make_tables(no_tw(d), no_tw(full), tag="_excl_taiwanese",
                                 title_sfx=" (excl. Taiwanese)",
                                 note_sfx=" Excludes Taiwanese (RACED 410) and Chinese-and-Taiwanese (RACED 420) "
                                          "respondents: Chinese = RACED 400 only.")
# ---------------------------------------------------------------- mean income by education category
MIN_N = 30
for split, fname in [(False, "fig5_income_by_education.png"), (True, "fig6_income_by_education_sex.png")]:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    dropped = []
    for ax, (v, lab, sub) in zip(axes, [("hh_inc", "Household income", d), ("ind_inc", "Individual income (employed)", ii)]):
        for g in GROUPS:
            for sex, ls, mk in ([(None, "-", "o")] if not split else [(0, "-", "o"), (1, "--", "s")]):
                s = sub[sub.group == g] if sex is None else sub[(sub.group == g) & (sub.female == sex)]
                m = s.groupby("edu_cat").apply(lambda x: pd.Series({"mean": np.average(x[v], weights=x.PERWT),
                                                                     "n": len(x)}), include_groups=False)
                m = m.reindex(EDU_CATS)
                name = f"{g}-Americans" if sex is None else f"{g}-American " + ("women" if sex else "men")
                dropped += [f"{lab.split(' ')[0].lower()}, {name}, {c} (n={int(r.n)})"
                            for c, r in m[m.n < MIN_N].iterrows()]
                y = m["mean"].where(m.n >= MIN_N) / 1000
                ax.plot(range(len(EDU_CATS)), y, color=COLORS[g], ls=ls, marker=mk, ms=5, lw=1.8, label=name)
        ax.set_title(lab, weight="bold")
        ax.set_xlabel("Highest level of education")
        ax.set_ylabel("Mean income ($ thousands)")
        ax.set_xticks(range(len(EDU_CATS)), EDU_CATS)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Mean income by highest level of education" + (", by sex" if split else ""), weight="bold")
    fig.tight_layout()
    save(fig, fname,
         "PERWT-weighted mean income in each education category (from EDUC: no high school = through grade 11; "
         "high school = grade 12; some college = 1-3 years of college, incl. associate's; college = 4 years; "
         "grad school = 5+ years). Household income: analysis sample (age 16+, not in group quarters, including "
         "people not in the labor force). Individual income: employed people only. No-high-school includes "
         "16-17-year-olds still in school. Points with fewer than "
         f"{MIN_N} observations are omitted" + (f": {'; '.join(dropped)}." if dropped else "."), width=150)

# ---------------------------------------------------------------- median gap CIs (fig 7)
def dummies(v):
    """Sparse 0/1 dummies for a categorical column, first category dropped."""
    codes, uniq = pd.factorize(v)
    return sp.csr_matrix((np.ones(len(v)), (np.arange(len(v)), codes)), shape=(len(v), len(uniq)))[:, 1:]


def median_gap(sub, fe_cols):
    """Weighted median (LAD) regression of ind_inc on Indian + FE dummies, solved as an LP.
    Returns the Indian coefficient and its PUMA-clustered SE (Parente & Santos Silva 2016)."""
    n = len(sub)
    X = sp.hstack([sp.csr_matrix(np.column_stack([np.ones(n), sub.indian.to_numpy(float)]))] +
                  [dummies(sub[c].to_numpy()) for c in fe_cols]).tocsr()
    y, w = sub.ind_inc.to_numpy(float), sub.PERWT.to_numpy(float)
    p = X.shape[1]
    A_eq = sp.hstack([X, sp.identity(n), -sp.identity(n)]).tocsc()
    lp = linprog(np.r_[np.zeros(p), 0.5 * w, 0.5 * w], A_eq=A_eq, b_eq=y,
                 bounds=[(None, None)] * p + [(0, None)] * (2 * n), method="highs-ipm")
    assert lp.status == 0, lp.message
    b = lp.x[:p]
    u = y - X @ b
    # Hall-Sheather bandwidth, scaled to residual units as in Stata's qreg2
    z = norm.ppf(0.5)
    hn = n ** (-1 / 3) * norm.ppf(0.975) ** (2 / 3) * (1.5 * norm.pdf(z) ** 2 / (2 * z ** 2 + 1)) ** (1 / 3)
    h = min(u.std(), np.subtract(*np.percentile(u, [75, 25])) / 1.34) * (norm.ppf(0.5 + hn) - norm.ppf(0.5 - hn))
    A = (X.T @ sp.diags(w * norm.pdf(u / h) / h) @ X).toarray()   # weighted density-at-zero Hessian
    codes, uniq = pd.factorize(sub.puma.to_numpy())
    P = sp.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(len(uniq), n))  # PUMA x obs
    S = (P @ sp.diags(w * (0.5 - (u < 0))) @ X).toarray()          # cluster score sums
    G = len(uniq)
    Ai = np.linalg.inv(A)
    V = G / (G - 1) * Ai @ (S.T @ S) @ Ai
    return b[1], np.sqrt(V[1, 1])

ROWS = [("Raw gap", []), ("Education", ["edu_cat"]), ("Industry", ["ind_fe"]),
        ("Education + industry", ["edu_cat", "ind_fe"])]
est = [(lab, *median_gap(ii, fe)) for lab, fe in ROWS]
fig, ax = plt.subplots(figsize=(9, 4))
for k, (lab, b, se) in enumerate(est):
    lo, hi = b - 1.96 * se, b + 1.96 * se
    c = ["#C0392B", "#E08E2B", "#2E86AB", "#3B9C5A"][k]
    ax.errorbar(b / 1000, k, xerr=[[(b - lo) / 1000], [(hi - b) / 1000]], fmt="o", color=c, ms=8, lw=2.5, capsize=6)
    usd = lambda v: ("−" if v < 0 else "") + f"\\${abs(v):,.0f}"
    ax.annotate(f"{usd(b)}  [{usd(lo)}, {usd(hi)}]", (b / 1000, k), xytext=(0, 11),
                textcoords="offset points", ha="center", color=c, fontsize=9.5, weight="bold")
ax.axvline(0, color="black", ls="--", lw=1)
ax.set_yticks(range(len(est)), [lab if fe == [] else "Controlling for " + lab.lower() for lab, fe in ROWS])
ax.set_ylim(len(est) - 0.4, -0.6)
ax.set_xlabel("Indian − Chinese median individual income gap ($ thousands)")
ax.set_title("The gap disappears after accounting for education and industry", weight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "fig7_median_gap_ci.png",
     "Points are the Indian-American coefficient from a PERWT-weighted median (least-absolute-deviations) "
     "regression of individual income (INCTOT) on an Indian-American indicator plus the listed controls as full "
     "sets of dummies (5 education categories; detailed IND industry codes). The raw gap row has no controls, so "
     "it equals the difference in weighted medians. Bars are 95% confidence intervals, estimate ± 1.96 SE, with "
     "SEs clustered by PUMA (STRATA) using the Parente & Santos Silva (2016) sandwich estimator for quantile "
     "regression (Gaussian kernel, Hall-Sheather bandwidth). Sample: employed Indian- and Chinese-Americans "
     f"(n = {len(ii):,}); Chinese includes Taiwanese and Chinese-and-Taiwanese (RACED 400, 410, 420). Incomes "
     "are heaped at round numbers, so median estimates move in round steps.", width=125)

# ---------------------------------------------------------------- Indian vs other groups (fig 8)
emp = raw[(raw.EMPSTAT == 1) & (raw.HHINCOME != NA_INC) & (raw.INCTOT != NA_INC)].copy()
emp["ind_inc"] = emp.INCTOT.astype(float)
emp["edu_cat"] = emp.EDUC.map(EDU_CAT)
emp["ind_fe"] = emp.IND
emp["indian"] = (emp.RACED == 610).astype(float)
has_hisp = "HISPAN" in emp
hisp = emp.HISPAN.between(1, 4) if has_hisp else pd.Series(False, index=emp.index)
COMPARE = [("White", (emp.RACE == 1) & ~hisp), ("Black", (emp.RACE == 2) & ~hisp),
           ("Hispanic/Latino", hisp if has_hisp else None),
           ("American Indian & Alaska Native", (emp.RACE == 3) & ~hisp),
           # Asian alone except Asian Indian and Pacific Islanders (RACED 680+); includes Chinese
           ("Non-Indian Asian", (emp.RACE.isin([4, 5]) | ((emp.RACE == 6) & (emp.RACED < 680))) & (emp.RACED != 610) & ~hisp)]
cmp_est, cmp_n = {}, {}
MAX_CMP = 150_000
for lab, mask in COMPARE:
    if mask is None:
        continue
    cmp_n[lab] = int(mask.sum())
    other = emp[mask]
    if len(other) > MAX_CMP:  # ponytail: LP too slow beyond ~200k rows; random subsample, weights scaled up
        other = other.sample(MAX_CMP, random_state=0).assign(PERWT=lambda x: x.PERWT * cmp_n[lab] / MAX_CMP)
    sub = pd.concat([emp[emp.RACED == 610], other])
    cmp_est[lab] = [median_gap(sub, fe) for fe in ([], ["edu_cat", "ind_fe"])]
    print(lab, cmp_est[lab], flush=True)

fig, ax = plt.subplots(figsize=(10, 6.5))
for k, (lab, _) in enumerate(COMPARE):
    if lab not in cmp_est:
        ax.text(0, k, "  Missing: Hispanic origin (HISPAN) is not in the extract", va="center", ha="left",
                color="#777777", style="italic", fontsize=9.5)
        continue
    for (b, se), off, c in zip(cmp_est[lab], (-0.18, 0.18), ("#C0392B", "#2E6FB5")):
        lo, hi = b - 1.96 * se, b + 1.96 * se
        ax.errorbar(b / 1000, k + off, xerr=[[(b - lo) / 1000], [(hi - b) / 1000]], fmt="o", color=c, ms=7,
                    lw=2.3, capsize=5)
        ax.annotate(f"{usd(b)}  [{usd(lo)}, {usd(hi)}]", (hi / 1000, k + off), xytext=(6, 0),
                    textcoords="offset points", va="center", color=c, fontsize=9, weight="bold")
ax.axvline(0, color="black", ls="--", lw=1)
ax.set_yticks(range(len(COMPARE)), [f"vs. {lab}" + (f"\n(n = {cmp_n[lab]:,})" if lab in cmp_n else "")
                                    for lab, _ in COMPARE])
ax.set_ylim(len(COMPARE) - 0.4, -0.6)
ax.set_xlim(right=ax.get_xlim()[1] * 1.45)
ax.errorbar([], [], xerr=[], fmt="o", color="#C0392B", label="Raw gap")
ax.errorbar([], [], xerr=[], fmt="o", color="#2E6FB5", label="Controlling for education + industry")
ax.legend(frameon=False, loc="lower right")
ax.set_xlabel("Indian − other group median individual income gap ($ thousands)")
ax.set_title("Indian-American median income gap with other groups, before and after controls", weight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "fig8_median_gap_ci_by_group.png",
     "Each pair compares employed Asian Indian-Americans (RACED 610, n = "
     f"{int(emp.indian.sum()):,}) with employed members of the listed group. Red: raw gap = Indian-American "
     "coefficient from a PERWT-weighted median regression of individual income (INCTOT) on an Indian-American "
     "indicator alone (= difference in weighted medians). Blue: same regression adding dummies for 5 education "
     "categories and detailed IND industry codes. Bars are 95% confidence intervals, estimate ± 1.96 SE, with "
     "SEs clustered by PUMA (STRATA) using the Parente & Santos Silva (2016) sandwich estimator (Gaussian kernel, "
     "Hall-Sheather bandwidth). Groups are single-race (RACE): White, Black, American Indian & Alaska Native; "
     "non-Indian Asian = Chinese, Japanese and other Asian single-race codes (RACED 400-679 except 610), "
     "excluding Pacific Islanders. Multiracial and some-other-race respondents are not shown. "
     + ("Hispanic/Latino = HISPAN 1-4 of any race; the race groups exclude Hispanics."
        if has_hisp else "The extract has no Hispanic-origin variable (HISPAN), so the Hispanic/Latino row is "
        "missing and the race groups include Hispanics of that race.")
     + " Sample: employed, not in group quarters, valid INCTOT. Groups with more than "
     f"{MAX_CMP:,} observations ({', '.join(l for l, n in cmp_n.items() if n > MAX_CMP)}) are each represented by a random subsample of {MAX_CMP:,} with PERWT scaled "
     "up by the inverse sampling fraction, because the median regression is too slow on the full sample; "
     "n shows the full group size.", width=135)

print(rt.to_string(), "\n", dec.to_string(), "\n", rt_ntw.to_string(), "\n", dec_ntw.to_string())
print(pd.DataFrame(est, columns=["row", "gap", "se"]).to_string())
