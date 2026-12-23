"""Run from the project root: python -m unittest tests.test_topic_peaks"""
import unittest

import pandas as pd

from analysis.topic_peaks import topic_peaks


def monthly(counts, total=100):
    """One topic, `total` articles per month, starting in January 2025."""
    months = pd.date_range("2025-01-01", periods=len(counts), freq="MS")
    return pd.DataFrame({
        "year_month": months.strftime("%Y-%m"),
        "topic_label": "economy",
        "articles_count": counts,
        "total_articles_in_month": total,
        "topic_share": [c / total for c in counts],
    })


class TopicPeaksTest(unittest.TestCase):
    def test_clear_peak_is_found(self):
        peaks = topic_peaks(monthly([10, 12, 9, 11, 10, 12, 40, 11]))
        self.assertEqual(peaks["year_month"].tolist(), ["2025-07"])
        # The average must come from the six previous months only.
        self.assertAlmostEqual(peaks.loc[0, "roll_mean"], 0.1067, places=4)

    def test_normal_months_give_no_peak(self):
        self.assertTrue(topic_peaks(monthly([10, 12, 9, 11, 10, 12, 11, 10])).empty)

    def test_not_enough_history_gives_no_peak(self):
        self.assertTrue(topic_peaks(monthly([10, 12, 40])).empty)

    def test_month_with_too_few_articles_is_ignored(self):
        data = monthly([10, 12, 9, 11, 10, 12, 4])
        data.loc[6, ["total_articles_in_month", "topic_share"]] = [4, 1.0]
        self.assertTrue(topic_peaks(data).empty)


if __name__ == "__main__":
    unittest.main()
