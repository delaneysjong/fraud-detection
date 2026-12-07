import pandas as pd
import pytest

from features import build_model_frame


def _accounts():
    return pd.DataFrame({"account_id": [1001, 1002], "prior_chargebacks": [0, 2], "country": ["US", "CA"]})


def _transactions(**cols):
    data = {"transaction_id": [1], "account_id": [1001], "amount_usd": [50.0], "failed_logins_24h": [0]}
    data.update(cols)
    return pd.DataFrame(data)


def test_missing_account_raises_instead_of_scoring_as_safe():
    transactions = _transactions(transaction_id=[1, 2], account_id=[1001, 9999],
                                 amount_usd=[10, 20], failed_logins_24h=[0, 0])
    with pytest.raises(ValueError, match="2"):
        build_model_frame(transactions, _accounts())


def test_duplicate_account_rows_are_rejected():
    accounts = pd.concat([_accounts(), _accounts().iloc[[0]]], ignore_index=True)
    with pytest.raises(Exception):
        build_model_frame(_transactions(), accounts)


def test_account_fields_are_attached_without_changing_row_count():
    transactions = _transactions(transaction_id=[1, 2], account_id=[1002, 1002],
                                 amount_usd=[10, 20], failed_logins_24h=[0, 0])
    frame = build_model_frame(transactions, _accounts())
    assert len(frame) == 2
    assert frame["prior_chargebacks"].tolist() == [2, 2]
    assert frame["country"].tolist() == ["CA", "CA"]


@pytest.mark.parametrize("amount, expected", [(999.99, 0), (1000, 1), (2400, 1)])
def test_is_large_amount_flag_starts_at_1000(amount, expected):
    frame = build_model_frame(_transactions(amount_usd=[amount]), _accounts())
    assert frame["is_large_amount"].iloc[0] == expected


@pytest.mark.parametrize("logins, expected", [(0, "none"), (1, "low"), (2, "low"), (3, "high"), (50, "high")])
def test_login_pressure_bands(logins, expected):
    frame = build_model_frame(_transactions(failed_logins_24h=[logins]), _accounts())
    assert frame["login_pressure"].iloc[0] == expected
