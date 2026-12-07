import pandas as pd
import pytest

from features import build_model_frame


def test_missing_account_raises_instead_of_scoring_as_safe():
    transactions = pd.DataFrame(
        {"transaction_id": [1, 2], "account_id": [1001, 9999], "amount_usd": [10, 20], "failed_logins_24h": [0, 0]}
    )
    accounts = pd.DataFrame({"account_id": [1001], "prior_chargebacks": [0]})
    with pytest.raises(ValueError, match="2"):
        build_model_frame(transactions, accounts)
