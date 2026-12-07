import pandas as pd
import pytest

from analyze_fraud import score_transactions, summarize_results


def _scored(rows):
    return pd.DataFrame(rows, columns=["transaction_id", "amount_usd", "risk_label"])


def _chargebacks(rows):
    return pd.DataFrame(rows, columns=["transaction_id", "loss_amount_usd"])


@pytest.fixture
def summary():
    scored = _scored([(1, 100, "high"), (2, 300, "high"), (3, 50, "medium"), (4, 40, "low")])
    # Transaction 999 is not in the scored data and must not leak into any total.
    chargebacks = _chargebacks([(1, 80.0), (4, 40.0), (999, 5000.0)])
    return summarize_results(scored, chargebacks).set_index("risk_label")


def test_summary_exact_numbers_for_high_band(summary):
    row = summary.loc["high"]
    assert row["transactions"] == 2
    assert row["total_amount_usd"] == 400
    assert row["avg_amount_usd"] == 200
    assert row["chargebacks"] == 1
    assert row["fraud_loss_usd"] == 80.0
    assert row["false_positives"] == 1  # transaction 2 was flagged but clean
    assert row["chargeback_rate"] == 0.5


def test_summary_exact_numbers_for_medium_and_low_bands(summary):
    medium, low = summary.loc["medium"], summary.loc["low"]
    assert (medium["transactions"], medium["chargebacks"], medium["fraud_loss_usd"]) == (1, 0, 0)
    assert medium["false_positives"] == 1 and medium["chargeback_rate"] == 0
    assert (low["transactions"], low["chargebacks"], low["fraud_loss_usd"]) == (1, 1, 40.0)
    assert low["false_positives"] == 0 and low["chargeback_rate"] == 1.0


def test_summary_totals_reconcile_with_inputs(summary):
    assert summary["transactions"].sum() == 4
    assert summary["total_amount_usd"].sum() == 490
    assert summary["chargebacks"].sum() == 2
    assert summary["fraud_loss_usd"].sum() == 120.0  # the unmatched $5,000 chargeback is excluded


def test_summary_always_lists_all_bands_in_severity_order():
    summary = summarize_results(_scored([(1, 10, "low")]), _chargebacks([]))
    assert summary["risk_label"].tolist() == ["high", "medium", "low"]
    empty = summary.set_index("risk_label").loc["high"]
    assert empty["transactions"] == 0 and empty["chargeback_rate"] == 0
    assert empty["total_amount_usd"] == 0 and empty["fraud_loss_usd"] == 0


def test_duplicate_chargeback_rows_do_not_double_count():
    scored = _scored([(1, 100, "high")])
    summary = summarize_results(scored, _chargebacks([(1, 100.0), (1, 100.0)])).set_index("risk_label")
    assert summary.loc["high", "chargebacks"] == 1
    assert summary.loc["high", "fraud_loss_usd"] == 100.0


def test_score_transactions_adds_score_and_label_for_every_row():
    accounts = pd.DataFrame({"account_id": [1, 2], "prior_chargebacks": [0, 2]})
    transactions = pd.DataFrame({
        "transaction_id": [10, 11], "account_id": [1, 2], "amount_usd": [20.0, 1250.0],
        "device_risk_score": [5, 81], "is_international": [0, 1],
        "velocity_24h": [1, 6], "failed_logins_24h": [0, 5],
    })
    scored = score_transactions(transactions, accounts).set_index("transaction_id")
    assert len(scored) == 2
    assert (scored.loc[10, "risk_score"], scored.loc[10, "risk_label"]) == (0, "low")
    assert (scored.loc[11, "risk_score"], scored.loc[11, "risk_label"]) == (100, "high")
