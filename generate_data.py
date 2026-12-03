"""Generate a synthetic retail transactions dataset (fixed seed, reproducible).

Customers are drawn from a few hidden behaviour profiles (loyal big spenders,
regulars, new customers, customers who stopped buying) so the clustering has
real structure to discover. The profile is NOT saved: the model must find it.
"""
import os

import numpy as np
import pandas as pd

SEED = 11
END = pd.Timestamp("2025-12-31")
# (share of customers, orders per year, avg basket $, days since last purchase range)
PROFILES = {
    "vip":      (0.12, 26, 140, (1, 20)),
    "regular":  (0.33, 10, 60, (5, 60)),
    "new":      (0.20, 3, 45, (1, 45)),
    "churning": (0.35, 4, 50, (150, 420)),
}


def generate(n_customers=1200, seed=SEED):
    rng = np.random.default_rng(seed)
    names = list(PROFILES)
    shares = [PROFILES[p][0] for p in names]
    rows, invoice = [], 500000
    for cid in range(1, n_customers + 1):
        _, freq, basket, (lo, hi) = PROFILES[names[rng.choice(len(names), p=shares)]]
        last = END - pd.Timedelta(days=int(rng.integers(lo, hi)))
        n = max(1, rng.poisson(freq * (0.4 if basket == 45 else 1.0)))
        span = 120 if freq == 3 else 365
        for k in range(n):
            invoice += 1
            day = last if k == 0 else last - pd.Timedelta(days=int(rng.integers(0, span)))
            rows.append({
                "invoice_id": invoice,
                "customer_id": f"CUST{cid:04d}",
                "invoice_date": day.date().isoformat(),
                "amount": round(float(rng.gamma(4, basket / 4)), 2),
            })
    return pd.DataFrame(rows).sort_values("invoice_date").reset_index(drop=True)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate()
    df.to_csv("data/transactions.csv", index=False)
    print(f"Wrote {len(df):,} transactions for {df.customer_id.nunique():,} customers to data/transactions.csv")
