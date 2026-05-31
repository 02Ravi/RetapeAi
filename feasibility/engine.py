"""Settlement Feasibility & Fee Engine.

Implements ``evaluate_offer`` per ``ASSIGNMENT.md``. Sketch of the approach:

* For each candidate ``k`` (number of creditor payments) within the rules'
  caps, build payment-vector candidates whose shape follows the creditor
  flags (even / balloon / staircase).
* For each candidate, simulate the SDA date-by-date (credits-before-debits)
  and distribute the program fee as front-loaded as possible.
  The fee distribution is solved exactly via a *suffix-min* trick on the
  no-fee balance trajectory: at each cadence date ``d``, the largest valid
  cumulative fee is ``min(fee_total, min_{s >= d} b_0(s))`` — this is the
  tightest bound that simultaneously satisfies ``cum_fee`` non-decreasing
  and ``cum_fee(s) <= b_0(s)`` at every later date ``s``.
* Across all feasible (k, shape) candidates, pick the one whose cumulative
  fee curve is lexicographically maximal (i.e. collects the most fee the
  soonest). Candidate construction order doubles as the tie-breaker so the
  shape implied by the flags wins exact ties.
* When no schedule fits, binary-search the minimum lump sum (placed on the
  earliest beneficial date) and the minimum uniform monthly draft increment
  that make some schedule fit. Apply the spec's guardrails.

All money is in integer cents. ``round(...)`` uses an explicit round-half-up
helper via ``decimal.Decimal`` (Python's built-in ``round`` is banker's
rounding and the spec forbids relying on it for the half cases).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from feasibility.models import (
    Client,
    CreditorRules,
    LedgerEntry,
    Offer,
    default_first_payment_date,
    monthly_payment_dates,
)


# ---------------------------------------------------------------------------
# Output dataclasses — Result.to_dict shape is part of the public API contract
# ---------------------------------------------------------------------------

@dataclass
class ScheduleRow:
    date: date
    creditor_payment_cents: int
    program_fee_cents: int
    bank_fee_cents: int
    balance_cents: int


@dataclass
class FundsOption:
    amount_cents: int
    within_guardrail: bool
    reason: str
    # lump-sum only:
    date: date | None = None
    # monthly-increment only:
    num_drafts: int | None = None


@dataclass
class AdditionalFunds:
    lump_sum: FundsOption
    monthly_increment: FundsOption


@dataclass
class Result:
    feasible: bool
    pay_shape_used: str | None = None
    schedule: list[ScheduleRow] | None = None
    additional_funds: AdditionalFunds | None = None

    def to_dict(self) -> dict:
        out: dict = {"feasible": self.feasible, "pay_shape_used": self.pay_shape_used}
        out["schedule"] = (
            [
                {
                    "date": r.date.isoformat(),
                    "creditor_payment_cents": r.creditor_payment_cents,
                    "program_fee_cents": r.program_fee_cents,
                    "bank_fee_cents": r.bank_fee_cents,
                    "balance_cents": r.balance_cents,
                }
                for r in self.schedule
            ]
            if self.schedule is not None
            else None
        )
        if self.additional_funds is None:
            out["additional_funds"] = None
        else:
            def opt(o: FundsOption) -> dict:
                d: dict = {
                    "amount_cents": o.amount_cents,
                    "within_guardrail": o.within_guardrail,
                    "reason": o.reason,
                }
                if o.date is not None:
                    d["date"] = o.date.isoformat()
                if o.num_drafts is not None:
                    d["num_drafts"] = o.num_drafts
                return d

            out["additional_funds"] = {
                "lump_sum": opt(self.additional_funds.lump_sum),
                "monthly_increment": opt(self.additional_funds.monthly_increment),
            }
        return out


# ---------------------------------------------------------------------------
# Money helpers
# ---------------------------------------------------------------------------

def round_half_up_mul(pct: float, cents: int) -> int:
    """``round(pct * cents)`` using true half-away-from-zero rounding.

    The spec forbids relying on Python's banker's rounding for the half case,
    so the product is taken through ``decimal.Decimal`` with explicit
    ``ROUND_HALF_UP``.
    """
    product = Decimal(str(pct)) * Decimal(int(cents))
    return int(product.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _offer_total(offer: Offer) -> int:
    return round_half_up_mul(offer.settlement_pct, offer.current_balance_cents)


def _program_fee_total(offer: Offer, rules: CreditorRules) -> int:
    return round_half_up_mul(rules.program_fee_pct, offer.original_balance_cents)


# ---------------------------------------------------------------------------
# Cadence helpers
# ---------------------------------------------------------------------------

def _first_payment_date(offer: Offer, client: Client) -> date:
    return offer.first_payment_date or default_first_payment_date(client)


def _cadence_until_horizon(first: date, horizon: date) -> list[date]:
    """Every cadence date in ``[first, horizon]`` (inclusive)."""
    if first > horizon:
        return []
    months = (horizon.year - first.year) * 12 + (horizon.month - first.month) + 2
    candidates = monthly_payment_dates(first, max(months, 1))
    return [d for d in candidates if d <= horizon]


def _creditor_cadence_dates(offer: Offer, client: Client, k: int) -> list[date] | None:
    first = _first_payment_date(offer, client)
    full = monthly_payment_dates(first, k)
    if len(full) != k or full[-1] > client.last_draft_date:
        return None
    return full


# ---------------------------------------------------------------------------
# Floor / token helpers
# ---------------------------------------------------------------------------

def _position_floor(pos_1based: int, rules: CreditorRules) -> int:
    """The minimum legal creditor-payment amount at a given 1-based position.

    Combines the base ``min_payment_cents`` with any ``min_payment_tiers``
    step-up that applies at this position. The token-pay rule is handled
    separately because it's a *count* constraint over the whole vector.
    """
    floor = rules.min_payment_cents
    for from_n, min_c in rules.min_payment_tiers:
        if pos_1based >= from_n:
            floor = max(floor, min_c)
    return floor


def _respects_token(payments: list[int], rules: CreditorRules) -> bool:
    base = rules.min_payment_cents
    return sum(1 for p in payments if p == base) <= rules.max_token_pays


def _floors_for(k: int, rules: CreditorRules) -> list[int]:
    return [_position_floor(i + 1, rules) for i in range(k)]


# ---------------------------------------------------------------------------
# Shape builders
# ---------------------------------------------------------------------------

def _build_even(k: int, offer_total: int, rules: CreditorRules) -> list[int] | None:
    """Equal payments, with leftover cents pushed onto the LATEST entries
    so the sequence stays non-decreasing (``as equal as possible``).
    """
    if k <= 0:
        return None
    base, rem = divmod(offer_total, k)
    payments = [base] * (k - rem) + [base + 1] * rem
    floors = _floors_for(k, rules)
    if any(p < f for p, f in zip(payments, floors)):
        return None
    if not _respects_token(payments, rules):
        return None
    return payments


def _build_balloon(k: int, offer_total: int, rules: CreditorRules) -> list[int] | None:
    """Early payments at their position floors; final payment absorbs the rest.

    Keeping the early creditor payments as low as the rules permit is what
    frees the most cash for the fee. The balloon is whatever's left.
    """
    if k <= 0:
        return None
    early = [_position_floor(i + 1, rules) for i in range(k - 1)]
    balloon = offer_total - sum(early)
    final_floor = _position_floor(k, rules)
    prior = early[-1] if early else 0
    if balloon < max(final_floor, prior):
        return None
    payments = early + [balloon]
    if not _respects_token(payments, rules):
        return None
    return payments


def _build_two_segment(
    n1: int, k: int, offer_total: int, floors: list[int], rules: CreditorRules
) -> list[int] | None:
    """Construct a non-decreasing two-level vector ``[L1]*n1 + [L2]*n2``.

    Picks the smallest legal ``L1`` (lowest creditor amount up front) such
    that ``L2 = (offer_total - n1*L1) / n2`` divides evenly and respects
    every constraint. Returns ``None`` if no such split exists.
    """
    n2 = k - n1
    if n2 <= 0 or n1 <= 0:
        return None
    f1 = max(floors[:n1])
    f2 = max(floors[n1:])
    # L1 ≤ offer_total // k  (because L2 ≥ L1 forces L1 ≤ average)
    # L1 ≤ (offer_total − n2·f2) / n1  (so L2 can still clear its floor)
    L1_max = offer_total // k
    if f2 > 0:
        L1_max = min(L1_max, (offer_total - n2 * f2) // n1)
    for L1 in range(f1, L1_max + 1):
        rem = offer_total - n1 * L1
        if rem % n2 != 0:
            continue
        L2 = rem // n2
        if L2 < L1 or L2 < f2:
            continue
        payments = [L1] * n1 + [L2] * n2
        if not _respects_token(payments, rules):
            continue
        return payments
    return None


def _build_staircase_candidates(
    k: int, offer_total: int, rules: CreditorRules, max_segments: int
) -> list[list[int]]:
    """All valid 1- and 2-segment vectors, in front-loading-preferred order.

    We expose multiple candidates (not just one) because feasibility is
    decided by the simulator, not by the construction. Different splits can
    front-load creditor amounts differently, and the right one depends on
    the draft / committed-ledger trajectory.
    """
    if k <= 0 or max_segments <= 0:
        return []
    floors = _floors_for(k, rules)
    candidates: list[list[int]] = []
    if max_segments >= 2:
        # n1 = k-1 holds the lowest level the longest — try those first so
        # that on a fee-priority tie the more-front-loaded shape wins.
        for n1 in range(k - 1, 0, -1):
            payments = _build_two_segment(n1, k, offer_total, floors, rules)
            if payments is not None:
                candidates.append(payments)
    # Single-segment (flat). Always a valid count of distinct levels.
    if offer_total % k == 0:
        L = offer_total // k
        if all(L >= f for f in floors):
            flat = [L] * k
            if _respects_token(flat, rules):
                candidates.append(flat)
    return candidates


def _candidates_for_k(
    k: int, offer_total: int, rules: CreditorRules
) -> list[list[int]]:
    """Choose builders by creditor flags. Order matters: the first feasible
    candidate at a fee-priority tie wins.
    """
    out: list[list[int]] = []
    if rules.even_pays:
        p = _build_even(k, offer_total, rules)
        if p is not None:
            out.append(p)
        return out
    if rules.is_ballooning_allowed:
        # Balloon first — when fee priorities tie we want the balloon-shaped
        # answer (e.g. case3's zero program fee leaves every candidate tied).
        p = _build_balloon(k, offer_total, rules)
        if p is not None:
            out.append(p)
        out.extend(
            _build_staircase_candidates(k, offer_total, rules, rules.max_segments)
        )
        return out
    out.extend(_build_staircase_candidates(k, offer_total, rules, rules.max_segments))
    return out


# ---------------------------------------------------------------------------
# Shape classification — what we report in ``pay_shape_used``
# ---------------------------------------------------------------------------

def _classify_shape(payments: list[int], rules: CreditorRules) -> str:
    if rules.even_pays:
        return "even"
    if len(payments) <= 1 or all(p == payments[0] for p in payments):
        return "even"
    if rules.is_ballooning_allowed and payments[-1] > payments[-2]:
        return "balloon"
    return "staircase"


# ---------------------------------------------------------------------------
# Ledger / simulation
# ---------------------------------------------------------------------------

def _build_committed(client: Client) -> tuple[dict[date, int], dict[date, int]]:
    """Aggregate committed ledger entries dated AFTER ``as_of_date``.

    Entries on or before ``as_of_date`` are already baked into
    ``current_balance_cents`` per the spec and must not be re-applied.
    """
    credits: dict[date, int] = {}
    debits: dict[date, int] = {}
    for e in client.ledger:
        if e.date <= client.as_of_date:
            continue
        bucket = credits if e.type == "credit" else debits
        bucket[e.date] = bucket.get(e.date, 0) + e.amount_cents
    return credits, debits


def _simulate_with_fee(
    payments: list[int],
    creditor_dates: list[date],
    client: Client,
    committed_credits: dict[date, int],
    committed_debits: dict[date, int],
    bank_fee: int,
    fee_total: int,
    horizon: date,
) -> list[ScheduleRow] | None:
    """Walk the ledger and produce schedule rows with the optimal fee split.

    First we run a no-fee pass to compute ``b_0(d)`` (the balance after
    credits/debits/creditor/bank at each cadence date) and to bail early if
    balance ever goes negative. Then we set ``cum_fee(d) = min(F, suffix_min
    b_0)`` — this is the proven upper bound; it's automatically non-decreasing
    because ``suffix_min`` is monotone in ``d``.
    """
    if not creditor_dates:
        return None
    first = creditor_dates[0]
    cadence_dates = _cadence_until_horizon(first, horizon)
    if not cadence_dates:
        return None
    creditor_amt = dict(zip(creditor_dates, payments))
    cadence_set = set(cadence_dates)

    all_dates = sorted(set(committed_credits) | set(committed_debits) | cadence_set)
    balance = client.current_balance_cents
    b_at_cadence: dict[date, int] = {}

    for d in all_dates:
        if d > horizon:
            return None
        balance += committed_credits.get(d, 0)
        balance -= committed_debits.get(d, 0)
        if balance < 0:
            return None
        if d in cadence_set:
            cred = creditor_amt.get(d, 0)
            bank = bank_fee if cred > 0 else 0
            balance -= cred + bank
            if balance < 0:
                return None
            b_at_cadence[d] = balance

    cad_sorted = sorted(b_at_cadence.keys())
    if not cad_sorted:
        return None

    # Suffix-min over cadence dates — the tightest upper bound on cum_fee at
    # each date given that cum_fee is non-decreasing AND cum_fee(s) <= b_0(s)
    # at every future cadence date ``s``.
    suffix_min: dict[date, int] = {}
    running_min: int | None = None
    for d in reversed(cad_sorted):
        v = b_at_cadence[d]
        running_min = v if running_min is None else min(running_min, v)
        suffix_min[d] = running_min

    if suffix_min[cad_sorted[-1]] < fee_total:
        return None  # can't fit the full program fee within the horizon

    cum_fee = 0
    rows: list[ScheduleRow] = []
    for d in cad_sorted:
        target_cum = min(fee_total, suffix_min[d])
        if target_cum < cum_fee:
            target_cum = cum_fee  # defensive — suffix_min is monotone, so unused in practice
        fee_now = target_cum - cum_fee
        cum_fee = target_cum
        cred = creditor_amt.get(d, 0)
        bank = bank_fee if cred > 0 else 0
        balance_at_d = b_at_cadence[d] - cum_fee
        rows.append(ScheduleRow(d, cred, fee_now, bank, balance_at_d))

    if cum_fee < fee_total:
        return None

    # Drop trailing fee-only-zero rows that contribute nothing.
    while rows and rows[-1].creditor_payment_cents == 0 and rows[-1].program_fee_cents == 0:
        rows.pop()

    return rows


# ---------------------------------------------------------------------------
# Top-level schedule search
# ---------------------------------------------------------------------------

def _fee_priority(rows: list[ScheduleRow]) -> tuple[int, ...]:
    """Cumulative program-fee-collected, in date order. Larger = better."""
    cum = 0
    out: list[int] = []
    for r in sorted(rows, key=lambda x: x.date):
        cum += r.program_fee_cents
        out.append(cum)
    return tuple(out)


def _find_feasible(
    client: Client, offer: Offer, rules: CreditorRules
) -> tuple[list[ScheduleRow], str] | None:
    offer_total = _offer_total(offer)
    fee_total = _program_fee_total(offer, rules)
    horizon = client.last_draft_date
    k_max = min(rules.max_payments, rules.max_terms)

    committed_credits, committed_debits = _build_committed(client)

    best: tuple[list[ScheduleRow], str] | None = None
    best_key: tuple[int, ...] | None = None

    for k in range(1, k_max + 1):
        creditor_dates = _creditor_cadence_dates(offer, client, k)
        if creditor_dates is None:
            continue
        for payments in _candidates_for_k(k, offer_total, rules):
            rows = _simulate_with_fee(
                payments,
                creditor_dates,
                client,
                committed_credits,
                committed_debits,
                rules.bank_fee_cents,
                fee_total,
                horizon,
            )
            if rows is None:
                continue
            key = _fee_priority(rows)
            # Strict >: on a tie we keep the first-found, which is the
            # flag-preferred shape (e.g. balloon ahead of staircase).
            if best_key is None or key > best_key:
                best = (rows, _classify_shape(payments, rules))
                best_key = key

    return best


# ---------------------------------------------------------------------------
# Part 2 — minimum extra funds
# ---------------------------------------------------------------------------

def _client_with_lump(client: Client, lump_date: date, L: int) -> Client:
    new_ledger = list(client.ledger)
    if L > 0:
        new_ledger.append(LedgerEntry(lump_date, L, "credit"))
    return Client(
        draft_amount_cents=client.draft_amount_cents,
        draft_day=client.draft_day,
        first_draft_date=client.first_draft_date,
        last_draft_date=client.last_draft_date,
        as_of_date=client.as_of_date,
        current_balance_cents=client.current_balance_cents,
        ledger=new_ledger,
    )


def _client_with_increment(client: Client, X: int) -> Client:
    """Add ``X`` to every future draft (credit dated after ``as_of_date``)."""
    if X == 0:
        return client
    new_ledger: list[LedgerEntry] = []
    for e in client.ledger:
        if e.type == "credit" and e.date > client.as_of_date:
            new_ledger.append(LedgerEntry(e.date, e.amount_cents + X, "credit"))
        else:
            new_ledger.append(e)
    return Client(
        draft_amount_cents=client.draft_amount_cents,
        draft_day=client.draft_day,
        first_draft_date=client.first_draft_date,
        last_draft_date=client.last_draft_date,
        as_of_date=client.as_of_date,
        current_balance_cents=client.current_balance_cents,
        ledger=new_ledger,
    )


def _num_future_drafts(client: Client) -> int:
    return sum(
        1 for e in client.ledger
        if e.type == "credit" and e.date > client.as_of_date
    )


def _earliest_lump_date(client: Client) -> date:
    """The earliest date on which a lump deposit is meaningful.

    Anything on or before ``as_of_date`` is by spec already in the SDA
    balance, so the lump needs to be strictly after.
    """
    if client.first_draft_date > client.as_of_date:
        candidate = client.first_draft_date
    else:
        candidate = client.as_of_date + timedelta(days=1)
    if candidate > client.last_draft_date:
        candidate = client.last_draft_date
    return candidate


def _binary_search_min(
    upper: int, is_feasible
) -> int | None:
    """Smallest ``x`` in ``[0, upper]`` with ``is_feasible(x)`` true.

    Assumes feasibility is monotone in ``x`` (adding more money can only
    help). Returns ``None`` if even ``upper`` isn't enough.
    """
    if not is_feasible(upper):
        return None
    lo, hi = 0, upper
    while lo < hi:
        mid = (lo + hi) // 2
        if is_feasible(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _compute_additional_funds(
    client: Client, offer: Offer, rules: CreditorRules
) -> AdditionalFunds:
    offer_total = _offer_total(offer)
    fee_total = _program_fee_total(offer, rules)
    # Generous upper for the binary search: anything sensible fits here.
    upper = max(1, offer_total + fee_total + rules.bank_fee_cents * rules.max_payments) * 10

    lump_date = _earliest_lump_date(client)

    def lump_feasible(L: int) -> bool:
        return _find_feasible(_client_with_lump(client, lump_date, L), offer, rules) is not None

    lump_amt = _binary_search_min(upper, lump_feasible)
    if lump_amt is None:
        lump_within = False
        lump_reason = "no lump sum within the search range makes the offer feasible"
        lump_amt = upper
    else:
        lump_cap = round_half_up_mul(0.65, offer_total)
        if lump_amt > lump_cap:
            lump_within = False
            lump_reason = (
                f"required lump {lump_amt} cents exceeds guardrail {lump_cap} "
                f"cents (65% of offer_total)"
            )
        else:
            lump_within = True
            lump_reason = ""

    def incr_feasible(X: int) -> bool:
        return _find_feasible(_client_with_increment(client, X), offer, rules) is not None

    incr_amt = _binary_search_min(upper, incr_feasible)
    num_drafts = _num_future_drafts(client)
    if incr_amt is None:
        incr_within = False
        incr_reason = "no monthly increment within the search range makes the offer feasible"
        incr_amt = upper
    else:
        incr_cap = max(10000, round_half_up_mul(0.40, client.draft_amount_cents))
        if incr_amt > incr_cap:
            incr_within = False
            incr_reason = (
                f"required increment {incr_amt} cents exceeds guardrail "
                f"{incr_cap} cents (max($100, 40% of draft_amount))"
            )
        else:
            incr_within = True
            incr_reason = ""

    return AdditionalFunds(
        lump_sum=FundsOption(
            amount_cents=lump_amt,
            within_guardrail=lump_within,
            reason=lump_reason,
            date=lump_date,
        ),
        monthly_increment=FundsOption(
            amount_cents=incr_amt,
            within_guardrail=incr_within,
            reason=incr_reason,
            num_drafts=num_drafts,
        ),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_offer(client: Client, offer: Offer, rules: CreditorRules) -> Result:
    """Evaluate a single offer. See ASSIGNMENT.md for the full specification."""
    feasible = _find_feasible(client, offer, rules)
    if feasible is not None:
        rows, shape = feasible
        return Result(feasible=True, pay_shape_used=shape, schedule=rows)
    additional = _compute_additional_funds(client, offer, rules)
    return Result(
        feasible=False,
        pay_shape_used=None,
        schedule=None,
        additional_funds=additional,
    )
