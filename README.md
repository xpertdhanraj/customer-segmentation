# 🎯 Customer Segmentation (RFM + K-Means)

Groups retail customers into actionable segments using **RFM analysis** (Recency, Frequency, Monetary) and **K-Means clustering**, then suggests a marketing action for each segment.

![Segments](output/segments_pca.png)

## 🔍 Approach
1. Build RFM features for each customer from raw transactions
2. Log-transform the skewed values and standardise them
3. Pick the number of clusters with the **silhouette score** (k = 2…8)
4. Fit K-Means and give each cluster a business name with explainable rules
5. Visualise the clusters with **PCA** and profile each segment

## 📊 Results
| Segment | Customers | Avg orders | Avg spend | Revenue share |
|---|---|---|---|---|
| Champions | 143 | 25.3 | $3,499 | 58% |
| Loyal Customers | 428 | 10.1 | $601 | 30% |
| Hibernating | 419 | 4.1 | $206 | 10% |
| New / Promising | 210 | 1.4 | $62 | 2% |

**Insight:** the 12% of customers in *Champions* bring in 58% of revenue and deserve a loyalty programme. The *Hibernating* group needs low-cost reactivation.

See [`output/RESULTS.md`](output/RESULTS.md) for the full table with recommended actions.

| Segment profiles | Choosing k |
|---|---|
| ![](output/segment_profiles.png) | ![](output/silhouette.png) |

## 🛠 Tech Stack
`Python` · `pandas` · `scikit-learn` · `K-Means` · `PCA` · `Matplotlib`

## 🚀 Run it locally
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py         # creates data/transactions.csv
python segmentation.py          # writes charts and CSVs to output/
pytest
```

> ℹ️ The transactions dataset is **synthetic**, generated with a fixed seed so results are reproducible.

Want real data? Try [UCI – Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): map its columns to `invoice_id, customer_id, invoice_date, amount` (amount = Quantity × Price).

**Author:** [Dhanraj Kumar](https://github.com/xpertdhanraj)
