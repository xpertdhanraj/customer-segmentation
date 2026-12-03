"""Customer segmentation with RFM features and K-Means clustering.

RFM = Recency (days since last purchase), Frequency (number of orders),
Monetary (total spend). Clusters are chosen with the silhouette score and
then given business-friendly names based on their average RFM values.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "transactions.csv")
OUT = os.path.join(HERE, "output")
SEED = 42
COLORS = {"Champions": "#16a34a", "Loyal Customers": "#2563eb", "New / Promising": "#f59e0b", "At Risk": "#e11d48", "Hibernating": "#64748b"}


def build_rfm(tx, snapshot=None):
    tx = tx.copy()
    tx["invoice_date"] = pd.to_datetime(tx["invoice_date"])
    snapshot = snapshot or tx["invoice_date"].max() + pd.Timedelta(days=1)
    rfm = tx.groupby("customer_id").agg(
        recency=("invoice_date", lambda d: (snapshot - d.max()).days),
        frequency=("invoice_id", "nunique"),
        monetary=("amount", "sum"),
    )
    rfm["monetary"] = rfm["monetary"].round(2)
    return rfm


def prepare(rfm):
    """Log-transform (RFM values are skewed) then standardise."""
    return StandardScaler().fit_transform(np.log1p(rfm[["recency", "frequency", "monetary"]]))


def choose_k(X, k_range=range(2, 9)):
    scores = {}
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
        scores[k] = silhouette_score(X, labels)
    return max(scores, key=scores.get), scores


def name_segments(profile, avg_frequency, inactive_days=180):
    """Give each cluster a readable name from its mean RFM values.

    Rules (simple and explainable to a marketing team):
    - no purchase for `inactive_days`+ -> "At Risk" if they used to buy often, else "Hibernating"
    - the active cluster with the highest spend -> "Champions"
    - other active clusters that buy more often than average -> "Loyal Customers"
    - remaining active clusters -> "New / Promising"
    """
    active = profile[profile["recency"] < inactive_days]
    champion = active["monetary"].idxmax() if len(active) else None
    names = {}
    for cid, row in profile.iterrows():
        if row.recency >= inactive_days:
            names[cid] = "At Risk" if row.frequency >= avg_frequency else "Hibernating"
        elif cid == champion:
            names[cid] = "Champions"
        elif row.frequency >= avg_frequency:
            names[cid] = "Loyal Customers"
        else:
            names[cid] = "New / Promising"
    return names


def segment(tx, k=None):
    rfm = build_rfm(tx)
    X = prepare(rfm)
    scores = None
    if k is None:
        k, scores = choose_k(X)
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    rfm["cluster"] = km.labels_
    profile = rfm.groupby("cluster")[["recency", "frequency", "monetary"]].mean()
    rfm["segment"] = rfm["cluster"].map(name_segments(profile, rfm["frequency"].mean()))
    return rfm, X, k, scores


def summarise(rfm):
    s = rfm.groupby("segment").agg(
        customers=("recency", "size"), avg_recency_days=("recency", "mean"),
        avg_orders=("frequency", "mean"), avg_spend=("monetary", "mean"), total_revenue=("monetary", "sum"),
    )
    s["revenue_share_pct"] = s["total_revenue"] / s["total_revenue"].sum() * 100
    return s.sort_values("avg_spend", ascending=False).round(1)


ACTIONS = {
    "Champions": "Reward them: early access, loyalty perks, ask for reviews and referrals.",
    "Loyal Customers": "Upsell premium products and offer membership or subscription plans.",
    "New / Promising": "Onboard well: welcome series, a second-purchase discount.",
    "At Risk": "Win back quickly: personalised offers and 'we miss you' emails.",
    "Hibernating": "Low-cost reactivation campaigns; don't overspend on this group.",
}


def plot(rfm, X, scores):
    os.makedirs(OUT, exist_ok=True)
    pts = PCA(n_components=2, random_state=SEED).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 5))
    for seg, color in COLORS.items():
        mask = (rfm["segment"] == seg).values
        if mask.any():
            ax.scatter(pts[mask, 0], pts[mask, 1], s=14, alpha=0.7, c=color, label=f"{seg} ({mask.sum()})")
    ax.set_title("Customer segments (PCA projection of RFM)", fontweight="bold", loc="left")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "segments_pca.png"), dpi=140)
    plt.close(fig)

    if scores:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.plot(list(scores), list(scores.values()), marker="o", color="#2563eb")
        best = max(scores, key=scores.get)
        ax.scatter([best], [scores[best]], s=120, facecolors="none", edgecolors="#e11d48", linewidths=2)
        ax.set_title("Choosing k: silhouette score", fontweight="bold", loc="left")
        ax.set_xlabel("number of clusters (k)")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "silhouette.png"), dpi=140)
        plt.close(fig)

    s = summarise(rfm)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, col, title in zip(axes, ["avg_recency_days", "avg_orders", "avg_spend"], ["Avg recency (days)", "Avg orders", "Avg spend ($)"]):
        ax.bar(s.index, s[col], color=[COLORS[i] for i in s.index])
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "segment_profiles.png"), dpi=140)
    plt.close(fig)


def main():
    if not os.path.exists(DATA):
        import generate_data
        os.makedirs(os.path.dirname(DATA), exist_ok=True)
        generate_data.generate().to_csv(DATA, index=False)
    tx = pd.read_csv(DATA)
    rfm, X, k, scores = segment(tx)
    plot(rfm, X, scores)
    rfm.to_csv(os.path.join(OUT, "customer_segments.csv"))
    summary = summarise(rfm)
    summary.to_csv(os.path.join(OUT, "segment_summary.csv"))

    lines = ["# Customer Segmentation Results", "", f"Best number of clusters (silhouette): **k = {k}**", "",
             "| Segment | Customers | Avg recency (days) | Avg orders | Avg spend ($) | Revenue share | Recommended action |",
             "|---|---|---|---|---|---|---|"]
    for seg, r in summary.iterrows():
        lines.append(f"| {seg} | {int(r.customers)} | {r.avg_recency_days} | {r.avg_orders} | {r.avg_spend:,.0f} | {r.revenue_share_pct}% | {ACTIONS[seg]} |")
    lines += ["", "![Segments](segments_pca.png)", "", "![Profiles](segment_profiles.png)", "", "![Silhouette](silhouette.png)"]
    with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"k = {k}  (silhouette scores: { {kk: round(v, 3) for kk, v in scores.items()} })")
    print(summary.to_string())
    print("\nOutputs written to output/")


if __name__ == "__main__":
    main()
