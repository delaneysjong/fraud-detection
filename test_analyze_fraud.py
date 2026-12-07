import pandas as pd

from analyze_fraud import summarize_results


def _scored(rows):
    return pd.DataFrame(rows, columns=["transaction_id", "amount_usd", "risk_label"])


def _chargebacks(rows):
    return pd.DataFrame(rows, columns=["transaction_id", "loss_amount_usd"])


def test_summary_reports_fraud_loss_dollars_per_band():
    scored = _scored([(1, 100, "high"), (2, 200, "high"), (3, 50, "low")])
    summary = summarize_results(scored, _chargebacks([(1, 90.0), (3, 50.0)])).set_index("risk_label")
    assert summary.loc["high", "fraud_loss_usd"] == 90.0
    assert summary.loc["low", "fraud_loss_usd"] == 50.0


def test_summary_counts_false_positives_only_for_flagged_clean_transactions():
    scored = _scored([(1, 100, "high"), (2, 200, "medium"), (3, 50, "low"), (4, 60, "low")])
    summary = summarize_results(scored, _chargebacks([(1, 100.0), (4, 60.0)])).set_index("risk_label")
    assert summary.loc["high", "false_positives"] == 0
    assert summary.loc["medium", "false_positives"] == 1
    assert summary.loc["low", "false_positives"] == 0  # low is never "flagged"


def test_summary_always_lists_all_bands_in_severity_order():
    scored = _scored([(1, 10, "low")])
    summary = summarize_results(scored, _chargebacks([]))
    assert summary["risk_label"].tolist() == ["high", "medium", "low"]
    empty = summary.set_index("risk_label").loc["high"]
    assert empty["transactions"] == 0 and empty["chargeback_rate"] == 0


def test_duplicate_chargeback_rows_do_not_double_count():
    scored = _scored([(1, 100, "high")])
    summary = summarize_results(scored, _chargebacks([(1, 100.0), (1, 100.0)])).set_index("risk_label")
    assert summary.loc["high", "chargebacks"] == 1
    assert summary.loc["high", "fraud_loss_usd"] == 100.0
