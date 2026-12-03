import pandas as pd

import generate_data
import segmentation


def test_build_rfm():
    tx = pd.DataFrame({
        "invoice_id": [1, 2, 3],
        "customer_id": ["A", "A", "B"],
        "invoice_date": ["2025-01-01", "2025-01-10", "2025-01-05"],
        "amount": [10.0, 30.0, 5.0],
    })
    rfm = segmentation.build_rfm(tx)
    assert rfm.loc["A"].tolist() == [1, 2, 40.0]
    assert rfm.loc["B"].tolist() == [6, 1, 5.0]


def test_name_segments_rules():
    profile = pd.DataFrame(
        {"recency": [5, 300, 10, 250, 30], "frequency": [25, 9, 2, 3, 10], "monetary": [3000, 600, 90, 150, 700]},
        index=[0, 1, 2, 3, 4],
    )
    names = segmentation.name_segments(profile, avg_frequency=8)
    assert names == {0: "Champions", 1: "At Risk", 2: "New / Promising", 3: "Hibernating", 4: "Loyal Customers"}


def test_segmentation_finds_vips():
    tx = generate_data.generate(n_customers=400)
    rfm, _, k, scores = segmentation.segment(tx)
    assert 2 <= k <= 8 and len(scores) == 7
    assert rfm["segment"].notna().all()
    s = segmentation.summarise(rfm)
    # The top-spending segment should also be the most recent and most frequent
    top = s.index[0]
    assert s.loc[top, "avg_orders"] == s["avg_orders"].max()
    assert set(s.index) <= set(segmentation.COLORS)
