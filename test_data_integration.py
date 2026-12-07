"""Checks on the real NimbusPay CSV files, so data problems are not mistaken for logic problems."""
from pathlib import Path

import pandas as pd
import pytest

from analyze_fraud import score_transactions, summarize_results

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def data():
    return tuple(pd.read_csv(HERE / f"{name}.csv") for name in ("accounts", "transactions", "chargebacks"))


def test_every_transaction_has_an_account_and_every_chargeback_a_transaction(data):
    accounts, transactions, chargebacks = data
    assert transactions["account_id"].isin(accounts["account_id"]).all()
    assert chargebacks["transaction_id"].isin(transactions["transaction_id"]).all()


def test_ids_are_unique(data):
    accounts, transactions, chargebacks = data
    assert accounts["account_id"].is_unique
    assert transactions["transaction_id"].is_unique
    assert chargebacks["transaction_id"].is_unique


def test_chargeback_flag_matches_chargeback_file(data):
    _, transactions, chargebacks = data
    flagged = set(transactions.loc[transactions["chargeback_within_60d"] == 1, "transaction_id"])
    assert flagged == set(chargebacks["transaction_id"])


def test_input_values_are_in_valid_ranges(data):
    _, transactions, chargebacks = data
    assert (transactions["amount_usd"] > 0).all()
    assert transactions["device_risk_score"].between(0, 100).all()
    assert transactions["is_international"].isin([0, 1]).all()
    assert (chargebacks["loss_amount_usd"] > 0).all()


def test_real_data_scores_and_summary_reconcile(data):
    accounts, transactions, chargebacks = data
    scored = score_transactions(transactions, accounts)
    summary = summarize_results(scored, chargebacks)

    assert scored["risk_score"].between(0, 100).all()
    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == len(chargebacks)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_no_known_fraud_is_scored_low_risk(data):
    """Business regression test: this was the original bug (all $4,854.98 of fraud labelled low)."""
    accounts, transactions, chargebacks = data
    summary = summarize_results(score_transactions(transactions, accounts), chargebacks).set_index("risk_label")
    assert summary.loc["low", "chargebacks"] == 0
    assert summary.loc["low", "fraud_loss_usd"] == 0
