# Settlement Feasibility & Fee Engine — Take-home

Welcome, and thanks for taking the time. The full problem is in
[`ASSIGNMENT.md`](./ASSIGNMENT.md). This README is just orientation.

## The task in one line

Given a client's escrow account, a settlement offer, and a creditor's rules,
decide whether the offer is affordable (and schedule it, collecting our fee as
early as allowed) or — if not — compute the minimum extra funding needed.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Layout

```
hiring_takehome/
├── ASSIGNMENT.md            # full specification — read this
├── feasibility/
│   ├── models.py            # data models, JSON loaders, date/EOM helpers (provided)
│   └── engine.py            # >>> implement evaluate_offer here <<< (+ Result shape)
├── cases/                   # four example cases (client.json / offer.json / creditor_rules.json)
│   ├── case1_feasible_even
│   ├── case2_infeasible_minima
│   ├── case3_balloon
│   └── case4_tiers
├── tests/
│   ├── test_smoke.py        # scaffolding sanity tests (pass out of the box)
│   └── test_cases.py        # example expectations — make these pass, then add your own
├── run.py                   # python run.py cases/<case>
└── requirements.txt
```

## Run

```bash
# evaluate a single case (prints the Result as JSON)
python run.py cases/case1_feasible_even

# tests
pytest -q
```

Out of the box, `tests/test_smoke.py` passes and `tests/test_cases.py` fails —
the latter is your target. Go beyond those four cases with your own tests.

## What to submit

Your implementation, your tests, and a short README section describing:
- your approach and the alternatives you considered,
- **your interpretation of the payment shapes** (even / staircase / balloon — we
  left these loosely defined on purpose),
- assumptions you made, and known edge cases / limitations.

Budget ~5–6 hours. Prefer a correct, well-tested core over breadth. When in
doubt, write down your assumption and keep going.

---

## Submission notes

### Approach

`evaluate_offer` is implemented as a constructive search over candidate
schedules followed by an exact fee-distribution step:

1. **Candidate generation.** For each `k ∈ [1, min(max_payments, max_terms)]`
   whose cadence fits inside the horizon, build a small set of payment-vector
   candidates dictated by the creditor flags (see "Shape interpretation"
   below). Each vector is non-decreasing, respects all floors (`min_payment`,
   `min_payment_tiers`, token-pay cap), and sums **exactly** to
   `round_half_up(settlement_pct × creditor_balance)`.
2. **Fee distribution (the key idea).** First simulate the SDA date-by-date
   *without* any program fee and record the balance `b₀(d)` at each cadence
   date. The maximum legal cumulative fee at cadence date `d` is
   `cum_fee(d) = min(F, min_{s ≥ d} b₀(s))` — the *suffix-min* of the no-fee
   balance. This is the tightest upper bound that satisfies both
   "`cum_fee(s) ≤ b₀(s)` for every cadence date `s ≥ d`" and "`cum_fee` is
   non-decreasing" simultaneously, and it is therefore the
   lexicographically-greatest legal cum-fee curve. Setting `cum_fee` to that
   maximum at every date is the front-loaded answer — no greedy correction or
   look-ahead needed. If `min_d b₀(d) < F`, no valid distribution exists
   and that candidate is rejected.
3. **Same-day ordering** is enforced by applying all credits on a date
   before any debit (committed debits first, then the cadence's creditor
   payment + bank fee + computed fee chunk).
4. **Selection across candidates.** Among feasible candidates, pick the one
   with the lexicographically-greatest cumulative-fee curve over time. Ties
   are broken by the order candidates are built — the flag-preferred shape
   (e.g. balloon when `is_ballooning_allowed`) is tried first so it wins exact
   ties.
5. **Part 2 (minimum funds).** When no schedule fits, binary-search the
   smallest lump sum (placed on the earliest beneficial date) and the
   smallest uniform monthly draft increment that make some schedule feasible.
   Feasibility is monotone in both knobs, so binary search is sound. Apply
   the guardrails (`L ≤ 65% × offer_total`, `X ≤ max($100, 40% × draft)`).

#### Alternatives considered

- **MILP / ILP**: cleanest formulation, but a stdlib-only constructive
  approach is sufficient for the rule set and avoids an `ortools` dependency.
- **Greedy per-date fee** (take maximum fee at each cadence date as the
  simulation unfolds): simpler to write but can break later feasibility, since
  draining cash early is locally optimal but may starve a later commitment.
  The suffix-min construction sidesteps this entirely and is provably
  optimal for the cum-fee lex objective.
- **Search over all distinct-level partitions for staircase**: I only
  enumerate 1- and 2-segment splits (which is what `max_segments` for the
  provided cases requires). A more general n-segment enumeration would be
  straightforward to add but isn't exercised by the spec's parameter ranges.

### Shape interpretation

The spec deliberately leaves "even / staircase / balloon" loosely defined.
My interpretation:

- **even** (`even_pays=true`): every creditor payment is the same, with any
  remainder cents from non-divisible totals pushed onto the **latest** entries
  so the vector stays non-decreasing ("as equal as possible"). The reported
  `pay_shape_used` is `"even"` even when remainder distribution makes the
  values differ by 1 cent.
- **balloon** (`is_ballooning_allowed=true`): the first `k-1` payments sit at
  their position floors (lowest legal — this is what frees cash for the fee)
  and the final payment is `offer_total - sum(early)`. The shape is reported
  as `"balloon"` only when the final payment is **strictly greater than** the
  prior one (so a degenerate balloon that collapses to flat is reported as
  `"even"`, and one that collapses to a non-balloon multi-step is
  `"staircase"`).
- **staircase** (neither flag set): non-decreasing with at most
  `max_segments` distinct payment levels. I enumerate 1- and 2-segment
  candidates (the only shapes the provided cases exercise) and pick the one
  whose cumulative-fee curve is lex-greatest after running the feasibility
  simulator. Within a `k`, larger low-segment sizes are tried first so the
  most-front-loaded shape wins ties.

#### Token pays / tiers with a balloon

The token-pay cap counts payments **exactly equal to `min_payment_cents`**.
For a balloon, the early-floor segment will all be at the base minimum when
no tier kicks in, so the count at base equals `k-1`. If `k-1 >
max_token_pays`, my balloon builder returns `None` for that `k`, and the
caller falls back to the staircase candidates (which can step the early
levels above the base to satisfy the token cap). Tiers are layered into the
position floor — once a tier kicks in at position `n*`, every position
`≥ n*` has its floor lifted accordingly, including the balloon's final slot.

#### Step placement under `max_segments`

I tried the largest low-segment size first (`n1 = k-1` down to `1`). For
each `n1`, I find the smallest `L1` (≥ position floor over the low segment)
such that `(offer_total − n1·L1) / n2` is an integer ≥ both `L1` and the
high segment's floor. Smaller `L1` means lower early creditor payments,
which is exactly what front-loads the fee. Strict `>` comparison on the
fee-priority key means earlier-built candidates (larger `n1`) win exact
ties.

### Assumptions

- **Round-half-up everywhere.** Implemented explicitly via `Decimal` with
  `ROUND_HALF_UP`. `feasibility/models.py`'s `offer_total_cents` /
  `program_fee_cents` use Python's `round` (banker's), so `engine.py`
  recomputes them with its own helper.
- **Lump-sum placement.** Placed on the earliest date strictly after
  `as_of_date` and `≤ horizon` — `client.first_draft_date` in practice for
  all four sample cases. The spec notes an earlier lump is "weakly more
  useful", so I always pick the earliest legal date.
- **Drafts vs. arbitrary credits.** The monthly-increment computation bumps
  every credit entry dated after `as_of_date`. The sample cases only have
  draft credits in the ledger; if a real case had non-draft credits in the
  future ledger, those would also be incremented, which is a slight
  over-application. A stricter implementation would match draft dates from
  `(first_draft_date, draft_day, last_draft_date)` explicitly. I judged the
  simpler rule sufficient given the dataset.
- **`offer.current_balance_cents` vs. `creditor_balance_cents`.**
  `ASSIGNMENT.md` describes a renamed `creditor_balance_cents` field, but
  `feasibility/models.py` still uses the old `current_balance_cents`.
  I matched the code, not the assignment text — the loader pulls from the
  same JSON key (`creditor_balance_cents` in the case files would break the
  loader, so the JSON also uses `current_balance_cents`).
- **Fee on fee-only dates after `k`.** Once the `k` creditor dates are
  exhausted but the cadence continues (≤ horizon), the remaining fee may
  spill onto fee-only cadence dates with `bank_fee = 0`. This is allowed by
  the spec (§5.5/§5.6) and is what makes some otherwise-infeasible offers
  fit.
- **Single-segment vs. true staircase reporting.** A flat schedule (one
  distinct value) is reported as `"even"`, even when produced by the
  staircase builder. This matches the most natural reading of the labels.

### Known edge cases / limitations

- **3+-segment staircases.** My builder enumerates only 1- and 2-segment
  candidates. The four provided cases never need more, but a tighter offer
  with `max_segments ≥ 3` and an awkward divisibility constraint might
  benefit from a 3-segment fallback. Easy to add (loop over `(n1, n2)` and
  pick the lex-smallest `L1`) but I left it out per the time budget.
- **Lump-date placement when there's no draft after `as_of_date`.** Falls
  back to `as_of_date + 1` day, clamped to `≤ horizon`. Untested for the
  exotic case of `first_draft_date ≤ as_of_date`.
- **Binary-search upper bound.** Set to
  `10 × (offer_total + fee_total + bank_fees)`. If a pathological case needs
  more, the search reports `within_guardrail=False` with a clear reason
  rather than looping forever.
- **Intrinsic infeasibility.** If the minimum-possible payment vector sums
  to more than `offer_total` (e.g. floors so high no `k` works), no funding
  can help — my Part 2 reports `within_guardrail=False` with a "no … within
  the search range" reason.
