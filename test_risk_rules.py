import pytest

from risk_rules import label_risk, score_transaction


def _clean_tx(**overrides):
    """A baseline transaction that scores exactly 0; each test changes one signal."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_clean_transaction_scores_zero():
    assert score_transaction(_clean_tx()) == 0


# --- label_risk: every edge of the low / medium / high bands -----------------

@pytest.mark.parametrize(
    "score, expected",
    [(0, "low"), (10, "low"), (29, "low"),
     (30, "medium"), (35, "medium"), (59, "medium"),
     (60, "high"), (75, "high"), (100, "high")],
)
def test_label_risk_thresholds(score, expected):
    assert label_risk(score) == expected


# --- score_transaction: exact points at both sides of every threshold ---------

@pytest.mark.parametrize(
    "field, value, points",
    [
        # Purchase amount: $500 and $1,000 tiers
        ("amount_usd", 499.99, 0), ("amount_usd", 500, 10),
        ("amount_usd", 999.99, 10), ("amount_usd", 1000, 25),
        # Device risk score: 40 and 70 tiers
        ("device_risk_score", 39, 0), ("device_risk_score", 40, 10),
        ("device_risk_score", 69, 10), ("device_risk_score", 70, 25),
        # Transactions in last 24h: 3 and 6 tiers
        ("velocity_24h", 2, 0), ("velocity_24h", 3, 5),
        ("velocity_24h", 5, 5), ("velocity_24h", 6, 20),
        # Failed logins in last 24h: 2 and 5 tiers
        ("failed_logins_24h", 1, 0), ("failed_logins_24h", 2, 10),
        ("failed_logins_24h", 4, 10), ("failed_logins_24h", 5, 20),
        # Prior chargebacks: 1 and 2+ tiers
        ("prior_chargebacks", 0, 0), ("prior_chargebacks", 1, 5),
        ("prior_chargebacks", 2, 20), ("prior_chargebacks", 5, 20),
        # International flag
        ("is_international", 0, 0), ("is_international", 1, 15),
    ],
)
def test_each_rule_adds_the_expected_points(field, value, points):
    assert score_transaction(_clean_tx(**{field: value})) == points


def test_large_amount_adds_risk():
    assert score_transaction(_clean_tx(amount_usd=1200)) == 25


def test_riskier_signals_never_lower_the_score():
    """Guards against a rule being flipped backwards: more risk must not mean a lower score."""
    base = score_transaction(_clean_tx())
    for field, risky_value in [
        ("device_risk_score", 90), ("is_international", 1), ("velocity_24h", 10),
        ("failed_logins_24h", 8), ("prior_chargebacks", 3), ("amount_usd", 5000),
    ]:
        assert score_transaction(_clean_tx(**{field: risky_value})) > base, field


def test_points_add_up_across_rules():
    # device 50 (+10), amount 600 (+10), velocity 3 (+5), logins 2 (+10) = 35
    tx = _clean_tx(device_risk_score=50, amount_usd=600, velocity_24h=3, failed_logins_24h=2)
    assert score_transaction(tx) == 35
    assert label_risk(35) == "medium"


def test_score_is_capped_at_100():
    worst = _clean_tx(device_risk_score=99, is_international=1, amount_usd=9999,
                      velocity_24h=20, failed_logins_24h=20, prior_chargebacks=9)
    assert score_transaction(worst) == 100  # raw points would be 125


def test_known_fraud_pattern_scores_high():
    # Mirrors transaction 50003: large, international, risky device, high velocity, failed logins.
    tx = _clean_tx(device_risk_score=81, is_international=1, amount_usd=1250,
                   velocity_24h=6, failed_logins_24h=5)
    assert label_risk(score_transaction(tx)) == "high"
