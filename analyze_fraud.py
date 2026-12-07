from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


RISK_ORDER = ["high", "medium", "low"]


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    # One row per chargeback transaction, so a repeated record cannot double count.
    losses = chargebacks.drop_duplicates("transaction_id")[["transaction_id", "loss_amount_usd"]]
    df = scored.merge(losses, on="transaction_id", how="left")

    df["is_chargeback"] = df["loss_amount_usd"].notna().astype(int)
    df["fraud_loss_usd"] = df["loss_amount_usd"].fillna(0)
    # A false positive is a transaction we flagged (medium or high) that was not fraud.
    df["is_false_positive"] = ((df["risk_label"] != "low") & (df["is_chargeback"] == 0)).astype(int)

    summary = (
        df.groupby("risk_label")
        .agg(
            transactions=("transaction_id", "count"),
            total_amount_usd=("amount_usd", "sum"),
            avg_amount_usd=("amount_usd", "mean"),
            chargebacks=("is_chargeback", "sum"),
            fraud_loss_usd=("fraud_loss_usd", "sum"),
            false_positives=("is_false_positive", "sum"),
        )
        .reindex(RISK_ORDER)  # always show high, medium, low, even if a band is empty
        .fillna(0)
        .reset_index()
    )
    for col in ["transactions", "chargebacks", "false_positives"]:
        summary[col] = summary[col].astype(int)

    summary["chargeback_rate"] = (
        summary["chargebacks"] / summary["transactions"].where(summary["transactions"] > 0)
    ).fillna(0)
    return summary


def main() -> None:
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
            ]
        ]
        .sort_values(["risk_score", "amount_usd"], ascending=[False, False])
        .head(10)
        .to_string(index=False)
    )

    print("\nRisk summary\n")
    print(summarize_results(scored, chargebacks).to_string(index=False))


if __name__ == "__main__":
    main()
