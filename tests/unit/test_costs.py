import pytest

from quant.costs import costs_from_pair, fee_pct

PAIR = {"id": "btcidr", "trade_fee_percent_taker": 0.2, "trade_fee_percent_maker": 0.1}   # shape from /api/pairs


def test_fees_come_from_pair_metadata():
    c = costs_from_pair(PAIR)
    assert (c.entry_fee_pct, c.exit_fee_pct) == (0.2, 0.2)
    m = costs_from_pair(PAIR, entry="maker")
    assert (m.entry_fee_pct, m.exit_fee_pct) == (0.1, 0.2)       # maker entry, taker exit


def test_measured_commission_can_only_raise_cost():
    assert fee_pct(PAIR, "taker", measured_effective_pct=0.3) == 0.3        # taxes included in fills
    assert fee_pct(PAIR, "taker", measured_effective_pct=0.1) == 0.2        # never cheaper than the API fee


def test_missing_metadata_is_refused_not_guessed():
    with pytest.raises(KeyError):
        costs_from_pair({"id": "x"})
    with pytest.raises(ValueError):
        costs_from_pair(PAIR, entry="market")


def test_round_trip_reflects_measured_rate():
    base = costs_from_pair(PAIR).round_trip_pct
    taxed = costs_from_pair(PAIR, measured_taker_pct=0.3).round_trip_pct
    assert taxed == pytest.approx(base + 0.2)
