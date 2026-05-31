"""Edge-case tests beyond the four provided sample cases.

Covers: round-half-up boundaries; EOM vs. day-clamped cadence; token-pay /
tier interactions; the `max_segments` cap; exact-sum with awkward remainders;
same-day credits-before-debits with the balance landing at exactly $0; horizon
edges; fee-only dates carrying no bank fee; the "no fee before first creditor
payment" rule; and both Part-2 guardrail-fail paths.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from feasibility.engine import (
    _build_committed,
    _build_even,
    _build_staircase_candidates,
    _build_two_segment,
    _cadence_until_horizon,
    _classify_shape,
    _creditor_cadence_dates,
    _floors_for,
    _position_floor,
    _respects_token,
    evaluate_offer,
    round_half_up_mul,
)
from feasibility.models import Client, CreditorRules, LedgerEntry, Offer, add_months


# ---------------------------------------------------------------------------
# Helpers for building synthetic inputs
# ---------------------------------------------------------------------------

def _draft_ledger(first: date, last: date, amount: int) -> list[LedgerEntry]:
    """Monthly draft credits on the same day-of-month as ``first``, clamped to
    month length (so day=31 doesn't blow up on shorter months)."""
    out: list[LedgerEntry] = []
    i = 0
    while True:
        d = add_months(first, i)
        if d > last:
            break
        out.append(LedgerEntry(d, amount, "credit"))
        i += 1
    return out


def _mk_client(
    first: date,
    last: date,
    amount: int = 10000,
    *,
    extra: list[LedgerEntry] | None = None,
    as_of: date | None = None,
    current_balance: int = 0,
) -> Client:
    if as_of is None:
        as_of = first - timedelta(days=1)
    ledger = _draft_ledger(first, last, amount)
    if extra:
        ledger = ledger + list(extra)
    return Client(
        draft_amount_cents=amount,
        draft_day=first.day,
        first_draft_date=first,
        last_draft_date=last,
        as_of_date=as_of,
        current_balance_cents=current_balance,
        ledger=ledger,
    )


def _mk_rules(
    *,
    max_terms: int = 12,
    max_payments: int = 12,
    min_payment: int = 2500,
    max_token: int = 12,
    tiers: list[tuple[int, int]] | None = None,
    even: bool = False,
    balloon: bool = False,
    max_segments: int = 2,
    bank_fee: int = 0,
    program_fee_pct: float = 0.0,
) -> CreditorRules:
    return CreditorRules(
        max_terms=max_terms,
        max_payments=max_payments,
        min_payment_cents=min_payment,
        max_token_pays=max_token,
        min_payment_tiers=list(tiers or []),
        even_pays=even,
        is_ballooning_allowed=balloon,
        max_segments=max_segments,
        bank_fee_cents=bank_fee,
        program_fee_pct=program_fee_pct,
    )


def _mk_offer(
    creditor_balance: int = 100000,
    original_balance: int | None = None,
    settlement_pct: float = 0.5,
    first_payment: date | None = date(2026, 1, 31),
) -> Offer:
    return Offer(
        creditor="Test",
        current_balance_cents=creditor_balance,
        original_balance_cents=creditor_balance if original_balance is None else original_balance,
        settlement_pct=settlement_pct,
        first_payment_date=first_payment,
    )


# ---------------------------------------------------------------------------
# Money / rounding
# ---------------------------------------------------------------------------

def test_round_half_up_breaks_bankers_rounding():
    # Python's round(0.5) == 0 (banker's). Ours must round half up.
    assert round_half_up_mul(0.5, 1) == 1
    # 0.5 * 3 = 1.5 → 2 (half up), not 2 (banker's coincidentally agrees, but check 2.5).
    assert round_half_up_mul(0.5, 5) == 3  # 2.5 → 3
    # 0.25 * 10 = 2.5 → 3 (half up), but Python's round(2.5) == 2.
    assert round_half_up_mul(0.25, 10) == 3
    # 0.005 * 100 = 0.5 → 1.
    assert round_half_up_mul(0.005, 100) == 1


def test_round_half_up_negative_zero_and_exact():
    assert round_half_up_mul(0.0, 12345) == 0
    assert round_half_up_mul(1.0, 7) == 7
    assert round_half_up_mul(0.5, 100) == 50  # exact, no half case


# ---------------------------------------------------------------------------
# Floors / token rule
# ---------------------------------------------------------------------------

def test_position_floor_combines_base_and_tiers():
    rules = _mk_rules(
        min_payment=2500,
        tiers=[(5, 5000), (8, 7000)],
    )
    assert _position_floor(1, rules) == 2500
    assert _position_floor(4, rules) == 2500
    assert _position_floor(5, rules) == 5000
    assert _position_floor(7, rules) == 5000
    assert _position_floor(8, rules) == 7000
    assert _position_floor(100, rules) == 7000


def test_token_rule_counts_base_only():
    rules = _mk_rules(min_payment=2500, max_token=3)
    assert _respects_token([2500, 2500, 2500, 5000], rules)
    assert not _respects_token([2500, 2500, 2500, 2500, 5000], rules)
    # Payments just above base don't count toward the token cap.
    assert _respects_token([2500, 2501, 2502, 2503, 2504], rules)


# ---------------------------------------------------------------------------
# Cadence
# ---------------------------------------------------------------------------

def test_cadence_eom_anchored_starts_stay_eom():
    dates = _cadence_until_horizon(date(2026, 1, 31), date(2026, 5, 31))
    assert dates == [
        date(2026, 1, 31),
        date(2026, 2, 28),
        date(2026, 3, 31),
        date(2026, 4, 30),
        date(2026, 5, 31),
    ]


def test_cadence_mid_month_preserves_day_with_month_length_clamp():
    # Day 31 mid-month gets clamped to 28/30 in shorter months.
    dates = _cadence_until_horizon(date(2026, 1, 31), date(2026, 4, 30))
    # is_end_of_month(2026-01-31) is True, so this is actually treated as EOM.
    # Switch to day=30 explicitly to test clamping for mid-month days.
    dates2 = _cadence_until_horizon(date(2026, 1, 30), date(2026, 4, 30))
    assert dates2[0] == date(2026, 1, 30)
    assert dates2[1] == date(2026, 2, 28)  # clamped (Feb only has 28 days in 2026)
    assert dates2[2] == date(2026, 3, 30)
    assert dates2[3] == date(2026, 4, 30)


def test_horizon_inclusive_and_exclusive():
    # Horizon date itself is allowed.
    assert _cadence_until_horizon(date(2026, 1, 31), date(2026, 1, 31)) == [
        date(2026, 1, 31)
    ]
    # One day earlier and the cadence is empty.
    assert _cadence_until_horizon(date(2026, 1, 31), date(2026, 1, 30)) == []


def test_creditor_cadence_returns_none_when_past_horizon():
    client = _mk_client(date(2026, 1, 1), date(2026, 3, 31), 1000)
    offer = _mk_offer(first_payment=date(2026, 1, 31))
    # k=3 fits exactly through March 31.
    assert _creditor_cadence_dates(offer, client, 3) == [
        date(2026, 1, 31),
        date(2026, 2, 28),
        date(2026, 3, 31),
    ]
    # k=4 would push to April 30, past horizon → None.
    assert _creditor_cadence_dates(offer, client, 4) is None


# ---------------------------------------------------------------------------
# Shape builders
# ---------------------------------------------------------------------------

def test_build_even_distributes_remainder_to_latest():
    rules = _mk_rules(min_payment=100, even=True, max_segments=1)
    assert _build_even(3, 10003, rules) == [3334, 3334, 3335]
    assert _build_even(4, 50002, rules) == [12500, 12500, 12501, 12501]
    assert _build_even(5, 50000, rules) == [10000] * 5  # exact


def test_build_even_fails_when_below_floor():
    rules = _mk_rules(min_payment=5000, even=True, max_segments=1)
    # 10/3 ~ 3.33 — below the 5000 floor.
    assert _build_even(3, 9000, rules) is None


def test_max_segments_one_forces_flat_or_fails():
    rules = _mk_rules(min_payment=100, max_segments=1)
    cands = _build_staircase_candidates(4, 10000, rules, 1)
    # Only the divisible flat candidate is allowed.
    assert cands == [[2500] * 4]
    # Non-divisible offer → no flat → no candidates at max_segments=1.
    cands = _build_staircase_candidates(4, 10003, rules, 1)
    assert cands == []


def test_max_segments_two_caps_distinct_levels():
    rules = _mk_rules(min_payment=100, max_segments=2)
    cands = _build_staircase_candidates(6, 18000, rules, 2)
    assert cands, "expected at least one 2-segment candidate"
    for p in cands:
        assert len(set(p)) <= 2
        assert sum(p) == 18000
        assert all(p[i] <= p[i + 1] for i in range(len(p) - 1))


def test_two_segment_respects_tier_and_token_together():
    # 6 payments, tier at position 4 (floor 3000), max 3 token pays.
    rules = _mk_rules(min_payment=1000, max_token=3, tiers=[(4, 3000)], max_segments=2)
    floors = _floors_for(6, rules)
    p = _build_two_segment(3, 6, 12000, floors, rules)
    assert p == [1000, 1000, 1000, 3000, 3000, 3000]
    # With max_token=2, three base-rate payments would violate the token cap;
    # the smallest legal L1 jumps above the base.
    rules2 = _mk_rules(min_payment=1000, max_token=2, tiers=[(4, 3000)], max_segments=2)
    floors2 = _floors_for(6, rules2)
    p2 = _build_two_segment(3, 6, 12000, floors2, rules2)
    # No legal 3+3 split: 3 at 1000 → 3 tokens > 2; bumping L1 above 1000
    # forces 3*L1 > 3000, leaving < 9000 for the high tier (still 3 high
    # payments → L2 < 3000 → below floor). So the builder returns None.
    assert p2 is None


# ---------------------------------------------------------------------------
# Shape classification
# ---------------------------------------------------------------------------

def test_classify_shape_respects_flags():
    even_rules = _mk_rules(even=True)
    # even_pays always reports "even" regardless of remainder distribution.
    assert _classify_shape([100, 100, 101], even_rules) == "even"
    balloon_rules = _mk_rules(balloon=True)
    assert _classify_shape([100, 100, 100, 500], balloon_rules) == "balloon"
    # Same values but balloon flag off → just a staircase.
    other_rules = _mk_rules()
    assert _classify_shape([100, 100, 100, 500], other_rules) == "staircase"
    # All equal → "even" regardless of flag, when not even_pays.
    assert _classify_shape([100, 100, 100], other_rules) == "even"


# ---------------------------------------------------------------------------
# Simulation: same-day ordering & horizon
# ---------------------------------------------------------------------------

def test_same_day_credits_before_debits_lands_exactly_at_zero():
    """A credit on the same date as the creditor payment is applied first;
    a balance landing at exactly $0 is feasible."""
    client = _mk_client(
        date(2026, 1, 31),
        date(2026, 1, 31),
        amount=10000,
    )
    offer = _mk_offer(
        creditor_balance=10000,
        settlement_pct=1.0,
        first_payment=date(2026, 1, 31),
    )
    rules = _mk_rules(
        max_terms=1,
        max_payments=1,
        min_payment=100,
        even=True,
        max_segments=1,
        bank_fee=0,
        program_fee_pct=0.0,
    )
    r = evaluate_offer(client, offer, rules)
    assert r.feasible is True
    assert r.schedule is not None and len(r.schedule) == 1
    row = r.schedule[0]
    assert row.creditor_payment_cents == 10000
    assert row.balance_cents == 0  # exactly $0 is allowed


def test_committed_ledger_filters_past_as_of_date():
    """Ledger entries dated on or before as_of_date are baked into
    current_balance_cents and must not be re-applied."""
    client = Client(
        draft_amount_cents=1000,
        draft_day=1,
        first_draft_date=date(2026, 1, 1),
        last_draft_date=date(2026, 1, 1),
        as_of_date=date(2025, 12, 31),
        current_balance_cents=5000,
        ledger=[
            LedgerEntry(date(2025, 12, 31), 100000, "credit"),  # already baked in
            LedgerEntry(date(2026, 1, 1), 1000, "credit"),  # active
        ],
    )
    credits, debits = _build_committed(client)
    assert credits == {date(2026, 1, 1): 1000}
    assert debits == {}


# ---------------------------------------------------------------------------
# Fee timing rules
# ---------------------------------------------------------------------------

def test_no_program_fee_before_first_creditor_payment_date():
    """Fee is collected only on cadence dates (which start at first_payment_date),
    so it can never be collected on a date earlier than the first creditor payment."""
    client = _mk_client(date(2026, 1, 1), date(2026, 4, 1), amount=1000)
    offer = _mk_offer(
        creditor_balance=1000,
        original_balance=1000,
        settlement_pct=1.0,
        first_payment=date(2026, 2, 28),  # Feb cadence start; Jan drafts come earlier.
    )
    rules = _mk_rules(
        max_terms=1,
        max_payments=1,
        min_payment=100,
        even=True,
        max_segments=1,
        bank_fee=0,
        program_fee_pct=0.5,  # fee = 500
    )
    r = evaluate_offer(client, offer, rules)
    assert r.feasible is True
    assert r.schedule[0].date == date(2026, 2, 28)
    # All fee chunks are on cadence dates >= first_payment_date by construction.
    assert all(row.date >= date(2026, 2, 28) for row in r.schedule)
    # And the total fee is fully collected.
    assert sum(row.program_fee_cents for row in r.schedule) == 500


def test_fee_only_date_carries_no_bank_fee():
    """If the program fee can't fit on the k creditor dates, it spills onto
    later fee-only cadence dates — and those dates must not pay a bank fee."""
    client = _mk_client(date(2026, 1, 1), date(2026, 6, 1), amount=1000)
    offer = _mk_offer(
        creditor_balance=100,
        original_balance=10000,
        settlement_pct=1.0,
        first_payment=date(2026, 1, 31),
    )
    rules = _mk_rules(
        max_terms=1,
        max_payments=1,
        min_payment=100,
        even=True,
        max_segments=1,
        bank_fee=200,
        program_fee_pct=0.4,  # fee = 4000, spills across multiple dates
    )
    r = evaluate_offer(client, offer, rules)
    assert r.feasible is True
    # First row: creditor + bank.
    assert r.schedule[0].creditor_payment_cents == 100
    assert r.schedule[0].bank_fee_cents == 200
    # Subsequent rows are fee-only — no creditor, no bank fee.
    fee_only_rows = [row for row in r.schedule[1:] if row.program_fee_cents > 0]
    assert fee_only_rows, "expected at least one fee-only spill date"
    for row in fee_only_rows:
        assert row.creditor_payment_cents == 0
        assert row.bank_fee_cents == 0
    assert sum(row.program_fee_cents for row in r.schedule) == 4000


# ---------------------------------------------------------------------------
# Part 2 guardrails
# ---------------------------------------------------------------------------

def test_part2_lump_exceeds_65pct_guardrail():
    """A required lump > 65% of offer_total fails the lump guardrail."""
    # Horizon must reach the first cadence date (Jan 31) for any funding to help.
    client = _mk_client(date(2026, 1, 1), date(2026, 1, 31), amount=100)
    offer = _mk_offer(
        creditor_balance=1000,
        original_balance=1000,
        settlement_pct=1.0,
        first_payment=date(2026, 1, 31),
    )
    rules = _mk_rules(
        max_terms=1,
        max_payments=1,
        min_payment=100,
        even=True,
        max_segments=1,
        bank_fee=0,
        program_fee_pct=0.0,
    )
    r = evaluate_offer(client, offer, rules)
    assert r.feasible is False
    af = r.additional_funds
    assert af is not None
    # Need 900 to cover the 1000 creditor payment with only 100 in drafts.
    assert af.lump_sum.amount_cents == 900
    # 900 > 0.65 * 1000 = 650 → guardrail fail.
    assert af.lump_sum.within_guardrail is False
    assert "guardrail" in af.lump_sum.reason.lower()


def test_part2_increment_exceeds_guardrail():
    """A required increment > max($100, 40% of draft) fails the increment guardrail."""
    client = _mk_client(date(2026, 1, 1), date(2026, 1, 31), amount=30000)
    offer = _mk_offer(
        creditor_balance=1000000,
        original_balance=1000000,
        settlement_pct=1.0,
        first_payment=date(2026, 1, 31),
    )
    rules = _mk_rules(
        max_terms=1,
        max_payments=1,
        min_payment=100,
        even=True,
        max_segments=1,
        bank_fee=0,
        program_fee_pct=0.0,
    )
    r = evaluate_offer(client, offer, rules)
    assert r.feasible is False
    af = r.additional_funds
    # Required increment = 970_000 (so the single draft becomes 1_000_000).
    assert af.monthly_increment.amount_cents == 970000
    # Cap = max(10000, round(0.40 * 30000)) = 12000 — required vastly exceeds.
    assert af.monthly_increment.within_guardrail is False
    assert af.monthly_increment.num_drafts == 1
    assert "guardrail" in af.monthly_increment.reason.lower()


# ---------------------------------------------------------------------------
# Misc: balance non-negativity + exact sum
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case",
    [
        "case1_feasible_even",
        "case3_balloon",
        "case4_tiers",
    ],
)
def test_balance_non_negative_and_sum_exact_for_provided_cases(case: str):
    """For every feasible case, balance is non-negative on every row and the
    creditor payments sum exactly to round_half_up(settlement_pct × balance)."""
    from feasibility.models import load_case

    client, offer, rules = load_case(f"cases/{case}")
    r = evaluate_offer(client, offer, rules)
    assert r.feasible is True
    assert r.schedule is not None
    assert all(row.balance_cents >= 0 for row in r.schedule)
    total = sum(row.creditor_payment_cents for row in r.schedule)
    assert total == round_half_up_mul(offer.settlement_pct, offer.current_balance_cents)
    # And the program fee collected matches its computed total.
    fee_total = sum(row.program_fee_cents for row in r.schedule)
    assert fee_total == round_half_up_mul(rules.program_fee_pct, offer.original_balance_cents)
