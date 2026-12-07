from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


def _clean_tx(**overrides):
    """A low-risk baseline transaction; each test changes one signal."""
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


def test_risky_device_adds_risk():
    assert score_transaction(_clean_tx(device_risk_score=80)) > score_transaction(_clean_tx())


def test_international_adds_risk():
    assert score_transaction(_clean_tx(is_international=1)) > score_transaction(_clean_tx())


def test_high_velocity_adds_risk():
    assert score_transaction(_clean_tx(velocity_24h=7)) > score_transaction(_clean_tx())


def test_prior_chargebacks_add_risk():
    base = score_transaction(_clean_tx())
    assert score_transaction(_clean_tx(prior_chargebacks=1)) > base
    assert score_transaction(_clean_tx(prior_chargebacks=2)) > score_transaction(_clean_tx(prior_chargebacks=1))


def test_known_fraud_pattern_scores_high():
    # Mirrors transaction 50003: large, international, risky device, high velocity, failed logins.
    tx = _clean_tx(device_risk_score=81, is_international=1, amount_usd=1250,
                   velocity_24h=6, failed_logins_24h=5)
    assert label_risk(score_transaction(tx)) == "high"
