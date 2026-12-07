from __future__ import annotations

import pandas as pd


def build_model_frame(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    # A transaction with no matching account would silently score as low risk.
    missing = ~transactions["account_id"].isin(accounts["account_id"])
    if missing.any():
        ids = transactions.loc[missing, "transaction_id"].tolist()
        raise ValueError(f"Transactions with no matching account: {ids}")

    df = transactions.merge(accounts, on="account_id", how="left", validate="many_to_one")

    df["is_large_amount"] = (df["amount_usd"] >= 1000).astype(int)
    df["login_pressure"] = pd.cut(
        df["failed_logins_24h"],
        bins=[-1, 0, 2, 100],
        labels=["none", "low", "high"]
    )

    return df
