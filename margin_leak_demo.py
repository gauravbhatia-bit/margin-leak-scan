"""Margin Leak Scan: a small demo for B2B pricing and margin analysis.

One synthetic invoice export in, euros out. Everything here is synthetic: the company
"Rheinwerk Armaturen GmbH" does not exist and no real customer data is used.

What it does, in the order a Margin Scan would do it:
  1. Data-quality checks on the raw export (duplicates, missing cost, bad prices, returns).
  2. Quote-to-invoice gap: where the invoiced price is below the quoted price.
  3. Discount creep: customers whose quoted discount drifts up quarter after quarter.
  4. Cost pass-through lag: a cost increase that the prices followed too late.
  5. Price check: the same corridor used forward, so a rep can check a quote before it leaves.
  6. Sizes each leak in euros per year and ranks the first levers.
Because the data is synthetic, the leaks are planted, so the script also checks whether
the scan finds them (precision and recall). That is the honesty check for the method.

Run:  python margin_leak_demo.py      (needs pandas, numpy, matplotlib)
Out:  margin_scan_report.html, findings_*.csv, synthetic_invoices.csv
"""
import base64
import io
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent
rng = np.random.default_rng(42)

# ----------------------------------------------------------------------------
# 0. Synthetic company: 5 product clusters, 150 customers, 18 months of invoices
# ----------------------------------------------------------------------------
CLUSTERS = {  # list price range, cost ratio range
    "Pumps": ((150, 900), (0.58, 0.66)),
    "Valves": ((40, 260), (0.55, 0.62)),
    "Seals": ((6, 45), (0.50, 0.58)),
    "Motors": ((220, 1400), (0.66, 0.72)),
    "Spares": ((10, 120), (0.52, 0.60)),
}
SEGMENTS = {"OEM": 0.18, "Wholesale": 0.14, "Installer": 0.07}  # approved discount
MONTHS = pd.period_range("2025-07", "2026-12", freq="M")


def build_company():
    prods = []
    for cl, ((lo, hi), (clo, chi)) in CLUSTERS.items():
        for i in range(10):
            lp = round(float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), 2)
            prods.append((f"{cl[:2].upper()}-{i:02d}", cl, lp, round(lp * rng.uniform(clo, chi), 2)))
    prods = pd.DataFrame(prods, columns=["product", "cluster", "list_price", "unit_cost"])
    seg = rng.choice(list(SEGMENTS), size=150, p=[0.2, 0.35, 0.45])
    cust = pd.DataFrame({"customer": [f"C{i:03d}" for i in range(150)], "segment": seg})
    cust["rep"] = rng.choice(["R1", "R2", "R3", "R4", "R5", "R6", "R7"], size=150)
    # planted leak A: quote-to-invoice gap, 14 customers, mostly rep R7
    r7 = cust.index[cust.rep == "R7"].to_numpy()
    others = cust.index[cust.rep != "R7"].to_numpy()
    a_idx = list(rng.choice(r7, size=min(11, len(r7)), replace=False)) + list(rng.choice(others, size=3, replace=False))
    # planted leak B: discount creep, 10 customers
    pool = np.setdiff1d(cust.index.to_numpy(), a_idx)
    b_idx = list(rng.choice(pool, size=10, replace=False))
    cust["plant_gap"] = cust.index.isin(a_idx)
    cust["plant_creep"] = cust.index.isin(b_idx)
    return prods, cust


def build_invoices(prods, cust):
    rows = []
    n = 0
    for m_i, m in enumerate(MONTHS):
        q_i = m_i // 3
        for c in cust.itertuples():
            for _ in range(rng.poisson(8.0)):
                p = prods.iloc[int(rng.integers(len(prods)))]
                qty = int(max(1, rng.lognormal(2.0 if c.segment == "OEM" else 1.4, 0.7)))
                approved = SEGMENTS[c.segment] + (0.02 if qty >= 50 else 0.0)
                lp, cost = p.list_price, p.unit_cost
                # cost shock: Motors cost +9% from 2026-04, list price follows +2% only from 2026-07
                if p.cluster == "Motors" and m >= pd.Period("2026-04"):
                    cost = round(cost * 1.09, 2)
                if p.cluster == "Motors" and m >= pd.Period("2026-07"):
                    lp = round(lp * 1.09, 2)
                disc_q = approved + rng.normal(0, 0.008)
                if c.plant_creep:  # discount creeps up 0.9 points a quarter
                    disc_q += 0.009 * q_i
                quoted = round(lp * (1 - disc_q), 2)
                leak = max(0.0, rng.normal(0.003, 0.003))
                if c.plant_gap and m >= pd.Period("2026-03") and p.cluster in ("Valves", "Seals"):
                    leak += rng.uniform(0.04, 0.09)
                invoiced = round(quoted * (1 - leak), 2)
                n += 1
                rows.append((f"INV{n:06d}", m.to_timestamp() + pd.Timedelta(days=int(rng.integers(0, 27))),
                             c.customer, c.segment, c.rep, p["product"], p.cluster, qty, lp, quoted, invoiced, cost))
    df = pd.DataFrame(rows, columns=["invoice_line", "date", "customer", "segment", "rep", "product", "cluster",
                                     "qty", "list_price", "quoted_price", "invoiced_price", "unit_cost"])
    # planted data problems
    dup = df.sample(frac=0.010, random_state=1)
    df = pd.concat([df, dup], ignore_index=True)
    df.loc[df.sample(frac=0.006, random_state=2).index, "unit_cost"] = np.nan
    df.loc[df.sample(frac=0.004, random_state=3).index, "qty"] *= -1
    df.loc[df.sample(n=12, random_state=4).index, "invoiced_price"] *= 10  # typo: decimal slip
    return df.sort_values("date").reset_index(drop=True)


# ----------------------------------------------------------------------------
# 1. Data-quality checks
# ----------------------------------------------------------------------------
def data_quality(df):
    checks = []

    def add(name, bad_mask, action):
        checks.append((name, int(bad_mask.sum()), len(df), action))

    add("Duplicate invoice lines", df.duplicated("invoice_line", keep="first"), "dropped")
    add("Missing unit cost", df.unit_cost.isna(), "excluded from margin figures")
    add("Negative quantity without credit-note link", df.qty < 0, "excluded (returns need their own view)")
    add("Invoiced price above 3x list price (decimal slip?)", df.invoiced_price > 3 * df.list_price, "dropped")
    add("Quoted price above list price", df.quoted_price > df.list_price, "kept, flagged")
    add("Missing customer or product key", df.customer.isna() | df["product"].isna(), "dropped")
    add("Dates outside the export window", (df.date < "2025-07-01") | (df.date > "2026-12-31"), "dropped")
    add("Zero or negative invoiced price", df.invoiced_price <= 0, "dropped")
    dq = pd.DataFrame(checks, columns=["check", "lines_affected", "lines_total", "action"])
    clean = df.drop_duplicates("invoice_line").copy()
    clean = clean[(clean.qty > 0) & (clean.invoiced_price <= 3 * clean.list_price) & clean.unit_cost.notna()]
    return dq, clean.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2-4. The three leak finders
# ----------------------------------------------------------------------------
def quote_gap(d):
    """Quote-to-invoice gap in the last 9 months, per customer."""
    d = d[d.date >= "2026-04-01"].copy()
    d["quoted_rev"] = d.quoted_price * d.qty
    d["gap_eur"] = (d.quoted_price - d.invoiced_price) * d.qty
    g = d.groupby(["customer", "rep"]).agg(quoted_rev=("quoted_rev", "sum"), gap_eur=("gap_eur", "sum")).reset_index()
    g["gap_pct"] = g.gap_eur / g.quoted_rev * 100
    # baseline noise: the typical gap % across all customers (robust: median and MAD)
    med, mad = g.gap_pct.median(), (g.gap_pct - g.gap_pct.median()).abs().median() * 1.4826
    g["z"] = (g.gap_pct - med) / mad
    g["flag"] = (g.z > 4) & (g.gap_pct > 0.8)
    g["annual_eur"] = g.gap_eur / 9 * 12
    return g.sort_values("gap_eur", ascending=False)


def discount_creep(d, cust):
    """Customer-level drift of the quoted discount, in points per quarter, against the segment corridor."""
    d = d.copy()
    d["q"] = d.date.dt.to_period("Q").astype(str)
    d["disc"] = 1 - d.quoted_price / d.list_price
    d["rev"] = d.quoted_price * d.qty
    corridor = d.groupby(["segment", "q"]).disc.median().rename("corridor").reset_index()
    d = d.merge(corridor, on=["segment", "q"])
    d["excess"] = d.disc - d.corridor
    quarters = sorted(d.q.unique())
    rows = []
    for c, grp in d.groupby("customer"):
        pq = grp.groupby("q").excess.mean().reindex(quarters)
        pq_n = grp.groupby("q").size().reindex(quarters).fillna(0)
        ok = pq.notna() & (pq_n >= 3)
        if ok.sum() < 4:
            continue
        x = np.arange(len(quarters))[ok.to_numpy()]
        slope = np.polyfit(x, pq[ok].to_numpy(), 1)[0] * 100  # points per quarter
        rev = grp.rev.sum()
        last_excess = pq[ok].iloc[-1]
        rows.append((c, slope, last_excess * 100, rev))
    r = pd.DataFrame(rows, columns=["customer", "slope_pts_per_q", "excess_now_pts", "revenue"])
    r["flag"] = (r.slope_pts_per_q > 0.5) & (r.excess_now_pts > 2.0)
    last_year = d[d.date >= "2026-01-01"].groupby("customer").rev.sum() * 1.0
    r["annual_eur"] = r.customer.map(last_year).fillna(0) * r.excess_now_pts.clip(lower=0) / 100
    return r.sort_values("slope_pts_per_q", ascending=False), d


def pass_through(d):
    """Gross margin by cluster and month; sizes the margin lost on Motors while price lagged cost."""
    d = d.copy()
    d["m"] = d.date.dt.to_period("M")
    d["rev"] = d.invoiced_price * d.qty
    d["gm"] = (d.invoiced_price - d.unit_cost) * d.qty
    t = d.groupby(["cluster", "m"]).agg(rev=("rev", "sum"), gm=("gm", "sum")).reset_index()
    t["margin_pct"] = t.gm / t.rev * 100
    base = t[(t.m < pd.Period("2026-04"))].groupby("cluster").apply(lambda x: x.gm.sum() / x.rev.sum() * 100, include_groups=False)
    t["base_pct"] = t.cluster.map(base)
    t["lost_eur"] = ((t.base_pct - t.margin_pct) / 100 * t.rev).clip(lower=0)
    lag = t[(t.cluster == "Motors") & (t.m >= pd.Period("2026-04")) & (t.m < pd.Period("2026-07"))]
    return t, float(lag.lost_eur.sum()), base


def corridor_split(d):
    """Price corridor: the discount normally given for a segment and order size, learned from 2025.
    Splits every 2026 discount euro into intended (inside the corridor) and unintended (above it)."""
    d = d.copy()
    d["disc"] = 1 - d.quoted_price / d.list_price
    d["band"] = np.where(d.qty >= 50, "50+", "<50")
    corr = d[d.date < "2026-01-01"].groupby(["segment", "band"]).disc.median().rename("corridor")
    d = d.join(corr, on=["segment", "band"])
    seg_med = d[d.date < "2026-01-01"].groupby("segment").disc.median()
    d["corridor"] = d.corridor.fillna(d.segment.map(seg_med))  # rare segment/size combinations
    d["corridor_price"] = d.list_price * (1 - d.corridor)
    tol = 0.015  # 1.5 points of normal noise are not flagged
    d["unintended_eur"] = np.maximum(0, d.disc - d.corridor - tol) * d.list_price * d.qty
    d["discount_eur"] = d.disc * d.list_price * d.qty
    d["intended_eur"] = d.discount_eur - d.unintended_eur
    y = d[d.date >= "2026-01-01"]
    per = y.groupby("customer").agg(intended_eur=("intended_eur", "sum"), unintended_eur=("unintended_eur", "sum")).reset_index()
    return d, corr.reset_index(), per


TOL = 0.015  # same tolerance as in corridor_split


def price_check(dc, customer, product, qty, quoted_price=None):
    """Quote check for a sales rep, before the quote leaves: what is the corridor price for this customer,
    product and order size, and is the quoted price inside it? Plain statistics from the corridor, no model."""
    cust = dc[dc.customer == customer]
    prod = dc[dc["product"] == product]
    if cust.empty or prod.empty:
        raise ValueError("unknown customer or product")
    last = prod.sort_values("date").iloc[-1]  # current list price and unit cost
    band = "50+" if qty >= 50 else "<50"
    seg = cust.segment.iloc[0]
    corr_row = dc[(dc.segment == seg) & (dc.band == band)]
    corridor = float(corr_row.corridor.iloc[0])
    corridor_price = round(last.list_price * (1 - corridor), 2)
    floor_price = round(last.list_price * (1 - corridor - TOL), 2)  # lowest price still inside the corridor
    out = {"customer": customer, "segment": seg, "product": product, "qty": qty, "list_price": float(last.list_price),
           "corridor_pct": corridor, "corridor_price": corridor_price, "floor_price": floor_price,
           "margin_at_corridor_pct": round((corridor_price - last.unit_cost) / corridor_price * 100, 1)}
    if quoted_price is not None:
        over_eur = max(0.0, floor_price - quoted_price) * qty
        out.update({"quoted_price": float(quoted_price), "over_eur": round(over_eur, 2),
                    "verdict": "inside corridor" if quoted_price >= floor_price else "above corridor: ask sales why"})
    return out


def evidence_packets(d, gap, creep, per, n=3):
    """One packet per flagged customer: finding, euros, consistency, the exact lines, context route, action."""
    packets = []
    win = d[d.date >= "2026-04-01"]
    for r in gap[gap.flag].head(n).itertuples():
        g = win[win.customer == r.customer].copy()
        g["line_gap"] = (g.quoted_price - g.invoiced_price) * g.qty
        g = g[g.cluster.isin(["Valves", "Seals"])]
        hit = (g.invoiced_price < g.quoted_price * 0.98)
        top = g.sort_values("line_gap", ascending=False).head(3)
        packets.append({
            "kind": "Quote-to-invoice gap", "customer": r.customer, "euro_per_year": round(r.annual_eur),
            "consistency": f"{hit.mean():.0%} of {len(g)} Valves and Seals lines invoiced more than 2% below quote",
            "evidence": [f"{x.invoice_line}: quoted {x.quoted_price:.2f}, invoiced {x.invoiced_price:.2f}, qty {x.qty} ({x.cluster})" for x in top.itertuples()],
            "context": f"Sales rep {r.rep}; same pattern on {int(gap.flag.sum())} customers; peers' typical gap is about 0.3%",
            "action": "Review before next invoice run: check what was added after the quote (rebate, freight)"})
    cflag = creep[creep.flag].sort_values("unintended_eur", ascending=False)
    for r in cflag.head(n).itertuples():
        g = d[(d.customer == r.customer) & (d.date >= "2026-07-01")].copy()
        g["over"] = g.disc - g.corridor
        hit = g.over > 0.015
        top = g.sort_values("unintended_eur", ascending=False).head(3)
        packets.append({
            "kind": "Discount above corridor", "customer": r.customer, "euro_per_year": round(r.unintended_eur),
            "consistency": f"{hit.mean():.0%} of {len(g)} lines in the last two quarters above corridor + 1.5 points",
            "evidence": [f"{x.invoice_line}: discount {x.disc:.1%} vs corridor {x.corridor:.1%} ({x.segment}, qty {x.qty})" for x in top.itertuples()],
            "context": f"Drift of {r.slope_pts_per_q:.1f} points per quarter; no single quote looks wrong",
            "action": "Advisor: ask sales for the reason; if none, reset the corridor at the next quote"})
    return packets


def packet_html(p):
    ev = "".join(f"<li>{e}</li>" for e in p["evidence"])
    return (f'<div class="pkt"><div class="ph"><b>{p["kind"]}</b> | {p["customer"]}<span>{eur(p["euro_per_year"])} per year</span></div>'
            f'<div><i>Consistency:</i> {p["consistency"]}</div><div><i>Evidence:</i><ul>{ev}</ul></div>'
            f'<div><i>Context route:</i> {p["context"]}</div><div><i>Recommendation:</i> {p["action"]}</div></div>')


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def fig64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def eur(x):
    return f"EUR {x:,.0f}".replace(",", ".")


def table(df, cols, fmt=None):
    fmt = fmt or {}
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = ""
    for _, r in df.iterrows():
        body += "<tr>" + "".join(f"<td>{fmt.get(c, str)(r[c])}</td>" for c in cols) + "</tr>"
    return f"<table><tr>{head}</tr>{body}</table>"


def main():
    prods, cust = build_company()
    raw = build_invoices(prods, cust)
    raw.to_csv(OUT / "synthetic_invoices.csv", index=False)
    dq, d = data_quality(raw)
    d = d.merge(cust[["customer", "plant_gap", "plant_creep"]], on="customer")

    gap = quote_gap(d)
    creep, d2 = discount_creep(d, cust)
    mt, lag_eur, base = pass_through(d)
    dc, corr, per = corridor_split(d)
    creep = creep.merge(per, on="customer", how="left")
    packets = evidence_packets(dc, gap, creep, per)
    tot_int, tot_unint = float(per.intended_eur.sum()), float(per.unintended_eur.sum())

    # price check: quote examples and a backtest on the last quarter
    last_q = dc[dc.date >= "2026-10-01"].copy()
    last_q["above"] = (last_q.disc - last_q.corridor) > TOL
    grp = last_q.groupby(["plant_creep", "plant_gap"]).above.mean()
    rate_creep = float(last_q[last_q.plant_creep].above.mean())
    rate_normal = float(last_q[~last_q.plant_creep & ~last_q.plant_gap].above.mean())
    top_creep = creep[creep.flag].sort_values("unintended_eur", ascending=False).customer.iloc[0]
    normal_c = cust.customer[~cust.plant_creep & ~cust.plant_gap].iloc[3]
    examples = []
    for c, k in ((top_creep, 3), (normal_c, 2)):
        for r in dc[dc.customer == c].sort_values("date").tail(k).itertuples():
            examples.append(price_check(dc, c, r.product, int(r.qty), float(r.quoted_price)))

    truth_a = set(cust.customer[cust.plant_gap])
    truth_b = set(cust.customer[cust.plant_creep])
    fa, fb = set(gap.customer[gap.flag]), set(creep.customer[creep.flag])

    def pr(found, truth):
        tp = len(found & truth)
        return tp, len(found), len(truth), (tp / len(found) if found else 0), (tp / len(truth) if truth else 0)

    pa, pb = pr(fa, truth_a), pr(fb, truth_b)

    gap_year = float(gap[gap.flag].annual_eur.sum())
    creep_year = float(creep[creep.flag].unintended_eur.sum())
    revenue = float((d.invoiced_price * d.qty).sum())
    gm = float(((d.invoiced_price - d.unit_cost) * d.qty).sum())
    levers = pd.DataFrame({
        "lever": ["Quote-to-invoice gap (flagged customers, annualised)",
                  "Discount above price corridor (flagged customers, 2026)",
                  "Motors cost pass-through lag (Apr to Jun 2026, one-off)"],
        "eur": [gap_year, creep_year, lag_eur]}).sort_values("eur", ascending=False)

    gap.to_csv(OUT / "findings_quote_gap.csv", index=False)
    creep.to_csv(OUT / "findings_discount_creep.csv", index=False)
    dq.to_csv(OUT / "findings_data_quality.csv", index=False)
    corr.to_csv(OUT / "findings_price_corridor.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps({
        "gap": {"planted": pa[2], "flagged": pa[1], "correct": pa[0], "precision": pa[3], "recall": pa[4]},
        "creep": {"planted": pb[2], "flagged": pb[1], "correct": pb[0], "precision": pb[3], "recall": pb[4]},
        "unintended_total": tot_unint, "intended_total": tot_int, "bad_pct": (len(raw) - len(d)) / len(raw) * 100,
        "r7_share": float((gap[gap.flag].rep == "R7").mean() * 100),
        "price_check": {"lines_last_quarter": int(len(last_q)), "alert_rate_creep_customers": rate_creep,
                        "alert_rate_normal_customers": rate_normal}}, indent=2), encoding="utf-8")
    (OUT / "findings_price_check_examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    (OUT / "findings_evidence_packets.json").write_text(json.dumps(packets, indent=2), encoding="utf-8")

    # charts
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    f1, ax = plt.subplots(figsize=(7, 3.2))
    for cl, g in mt.groupby("cluster"):
        ax.plot(g.m.astype(str), g.margin_pct, label=cl, lw=2.4 if cl == "Motors" else 1.2,
                color="#c0392b" if cl == "Motors" else None, alpha=1 if cl == "Motors" else 0.7)
    ax.axvline("2026-04", color="grey", ls=":")
    ax.text("2026-04", ax.get_ylim()[1], " Motors cost +9%", va="top", fontsize=8, color="grey")
    ax.set_ylabel("Gross margin %"); ax.set_xticks(range(0, 18, 2)); ax.legend(ncol=5, fontsize=7, frameon=False, loc="lower left")
    ax.set_title("Gross margin by product cluster, monthly")
    c1 = fig64(f1)

    top = gap.head(15).iloc[::-1]
    f2, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(top.customer + " (" + top.rep + ")", top.gap_eur, color=["#c0392b" if f else "#95a5a6" for f in top.flag])
    ax.set_xlabel("EUR invoiced below quote, Apr to Dec 2026"); ax.set_title("Quote-to-invoice gap, top 15 customers")
    c2 = fig64(f2)

    f3, ax = plt.subplots(figsize=(7, 3.4))
    qs = sorted(d2.q.unique())
    for c in creep[creep.flag].head(4).customer:
        s = d2[d2.customer == c].groupby("q").excess.mean().reindex(qs) * 100
        ax.plot(qs, s, marker="o", label=c)
    typical = d2.groupby("q").excess.mean().reindex(qs) * 100
    ax.plot(qs, typical, color="grey", ls="--", label="all customers")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("Discount above segment median (points)"); ax.legend(fontsize=7, frameon=False, ncol=3)
    ax.set_title("Discount creep: four customers drifting upwards")
    c3 = fig64(f3)

    f4, ax = plt.subplots(figsize=(7, 2.4))
    ax.barh(levers.lever.str.replace(r" \(.*", "", regex=True), levers.eur, color="#2c3e50")
    for i, v in enumerate(levers.eur):
        ax.text(v, i, " " + eur(v), va="center", fontsize=8)
    ax.invert_yaxis(); ax.set_xlim(0, levers.eur.max() * 1.35); ax.set_title("First levers, in euros")
    c4 = fig64(f4)

    t10 = per.assign(tot=per.intended_eur + per.unintended_eur).sort_values("unintended_eur", ascending=False).head(10).iloc[::-1]
    f5, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(t10.customer, t10.intended_eur, color="#95a5a6", label="Intended (inside corridor)")
    ax.barh(t10.customer, t10.unintended_eur, left=t10.intended_eur, color="#c0392b", label="Unintended (above corridor)")
    ax.set_xlabel("Discount given in 2026, EUR"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Intended vs unintended discount, ten customers with most unintended")
    c5 = fig64(f5)
    corr_tbl = corr.assign(corridor=corr.corridor.map(lambda v: f"{v:.1%}"))
    pkt_html = "".join(packet_html(p) for p in packets)
    bad_pct = (len(raw) - len(d)) / len(raw) * 100
    r7_share = (gap[gap.flag].rep == "R7").mean() * 100
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Margin Scan demo (synthetic data)</title>
<style>body{{font:14px/1.5 -apple-system,Segoe UI,Arial;max-width:900px;margin:30px auto;padding:0 16px;color:#1a1a1a}}
h1{{margin-bottom:0}} .sub{{color:#666}} .kpi{{display:flex;gap:12px;margin:18px 0}} .kpi div{{flex:1;background:#f3f5f7;border-radius:8px;padding:12px}}
.kpi b{{font-size:20px;display:block}} table{{border-collapse:collapse;width:100%;font-size:12.5px;margin:8px 0}}
td,th{{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left}} img{{max-width:100%}} .note{{background:#fff8e1;padding:10px;border-radius:6px}}</style>
<h1>Margin Scan: first findings</h1>
<div class="sub">Rheinwerk Armaturen GmbH (fictional, synthetic data) | 18 months of invoice lines | one CSV export, no other input</div>
<p class="note">Demo built by Gaurav Bhatia as a test of the method. Every figure below comes from synthetic data with planted leaks, so the scan can be checked against the truth (see the last section).</p>
<div class="kpi"><div>Revenue analysed<b>{eur(revenue)}</b></div><div>Gross margin<b>{gm/revenue*100:.1f}%</b></div>
<div>Invoice lines cleaned<b>{len(d):,}</b>/{len(raw):,}</div><div>Leak found, per year<b>{eur(gap_year+creep_year)}</b></div></div>
<h2>1. First, can we trust the data?</h2>{table(dq, ["check","lines_affected","action"])}
<p>{bad_pct:.1f}% of the lines had a problem that would have distorted every price statistic. The scan fixes or excludes them before it measures anything.</p>
<h2>2. Where margin leaks</h2><img src="data:image/png;base64,{c4}">
<h3>Quote-to-invoice gap</h3><img src="data:image/png;base64,{c2}">
<p>{int(gap.flag.sum())} customers are invoiced 4 to 9 percent below their quote on Valves and Seals since March 2026, far outside the normal noise of about 0.3 percent.
{r7_share:.0f}% of them belong to sales rep R7. That points to a process (rebates or freight added after the quote), not to market pressure. First action: check R7's invoice approval path.</p>
{table(gap[gap.flag].head(8), ["customer","rep","gap_eur","gap_pct","annual_eur"], {"gap_eur": eur, "gap_pct": lambda v: f"{v:.1f}%", "annual_eur": eur})}
<h3>Discount creep</h3><img src="data:image/png;base64,{c3}">
<p>{int(creep.flag.sum())} customers get a larger quoted discount every quarter than their segment peers. No single quote looks wrong; the drift only shows over time.</p>
<h3>Price corridor: intended versus unintended discount</h3>
<p>The corridor is the discount normally given for a customer segment and order size, learned from 2025 (median). A discount inside it is intended policy. Anything more than 1.5 points above it is unintended.</p>
{table(corr_tbl, ["segment","band","corridor"])}
<img src="data:image/png;base64,{c5}">
<p>Of all discount given in 2026, {eur(tot_unint)} ({tot_unint/(tot_int+tot_unint)*100:.1f}%) sits above the corridor. The creep customers carry {eur(creep_year)} of it.</p>
<h3>Price check: the same corridor, used before the quote leaves</h3>
<p>The corridor also answers a forward question: what is the normal price for this customer, product and order size? A sales rep can check a quote in one step (<code>python margin_leak_demo.py --check C017 VA-03 120 85.50</code>). Plain statistics, no model: the corridor price is list price less the learned discount, and a quote is flagged only if it is more than 1.5 points below it.</p>
{table(pd.DataFrame(examples), ["customer","product","qty","corridor_price","quoted_price","margin_at_corridor_pct","verdict"], {"corridor_price": lambda v: f"{v:.2f}", "quoted_price": lambda v: f"{v:.2f}", "margin_at_corridor_pct": lambda v: f"{v}%"})}
<p>Backtest on the last quarter of 2026 ({len(last_q):,} lines): {rate_creep:.0%} of the lines of customers with planted discount creep would have been flagged at quote time, against {rate_normal:.0%} of the lines of normal customers. A flag is a question for the rep, not a block.</p>
<h3>Cost pass-through lag</h3><img src="data:image/png;base64,{c1}">
<p>Motors costs rose 9% in April 2026, but list prices followed only in July. Margin on Motors fell from {base['Motors']:.1f}% and recovered once prices caught up. Cost: {eur(lag_eur)} over the three months. First action: an automatic price review trigger when unit cost moves more than 3%.</p>
<h2>3. Evidence packets: every flag with its receipt</h2>
<style>.pkt{{border:1px solid #ccd;border-left:4px solid #c0392b;border-radius:6px;padding:8px 12px;margin:10px 0;font-size:12.5px}}
.ph{{display:flex;justify-content:space-between;font-size:14px;margin-bottom:4px}} .ph span{{color:#c0392b;font-weight:600}} .pkt ul{{margin:2px 0 4px 18px;padding:0}}</style>
{pkt_html}
<h2>4. Does the method find what was planted?</h2>
<table><tr><th>Leak</th><th>Planted</th><th>Flagged</th><th>Correct</th><th>Precision</th><th>Recall</th></tr>
<tr><td>Quote-to-invoice gap</td><td>{pa[2]}</td><td>{pa[1]}</td><td>{pa[0]}</td><td>{pa[3]:.0%}</td><td>{pa[4]:.0%}</td></tr>
<tr><td>Discount creep</td><td>{pb[2]}</td><td>{pb[1]}</td><td>{pb[0]}</td><td>{pb[3]:.0%}</td><td>{pb[4]:.0%}</td></tr></table>
<p>On real data there is no answer key, so this is the part a real Margin Scan replaces with the customer's own sales team confirming each flag. A flag is a question for sales, not a verdict.</p>
<h2>5. Go / No-Go</h2><p>Go to phase two if the sales team confirms the R7 pattern and the creep list. No-Go if the flagged gaps turn out to be agreed rebates that were missing from the quote file: then the fix is in the export, not in pricing.</p>
</html>"""
    (OUT / "margin_scan_report.html").write_text(html, encoding="utf-8")
    print(dq.to_string(index=False))
    print(f"\nrevenue {revenue:,.0f}  gm {gm/revenue*100:.1f}%  clean lines {len(d):,}/{len(raw):,}")
    print(f"gap flagged {pa[1]} (planted {pa[2]}, correct {pa[0]}): precision {pa[3]:.0%} recall {pa[4]:.0%}")
    print(f"creep flagged {pb[1]} (planted {pb[2]}, correct {pb[0]}): precision {pb[3]:.0%} recall {pb[4]:.0%}")
    print(levers.to_string(index=False))
    print(f"rep R7 share of gap flags: {r7_share:.0f}%  Motors base margin {base['Motors']:.1f}%")


def cli_check(args):
    """python margin_leak_demo.py --check CUSTOMER PRODUCT QTY [QUOTED_PRICE]"""
    prods, cust = build_company()
    raw = build_invoices(prods, cust)
    _, d = data_quality(raw)
    dc, _, _ = corridor_split(d)
    r = price_check(dc, args[0], args[1], int(args[2]), float(args[3]) if len(args) > 3 else None)
    for k, v in r.items():
        print(f"{k:24} {v}")


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        cli_check(sys.argv[sys.argv.index("--check") + 1:])
    else:
        main()
