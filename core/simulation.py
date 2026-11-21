"""Monte Carlo tender simulation: chance of winning and expected profit per markup.

Classic competitive-bidding logic (Friedman 1956 / Gates 1967), extended with the risks found in the LV:

    our bid      = our cost estimate × (1 + markup) + risks we priced in
    true cost    = our cost estimate × (1 + cost error) + risks that happen and were NOT priced in / asked
    competitor   = true project cost × (1 + their markup + their estimating error)
    win          = our bid is the lowest (Germany) or the second lowest (setting)
    profit       = our bid − true cost   (only counts when we win)

The best markup maximises expected profit = P(win) × E[profit | win], never below the minimum margin.
Winner's curse is built in: we tend to win exactly in the runs where our cost was underestimated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.models import Risk


@dataclass
class SimInput:
    cost_estimate: float                     # our direct costs + site overheads + company overheads, €
    n_competitors: int = 5
    competitor_markup_mean: float = 0.05     # typical markup of the others (W&G)
    competitor_markup_sd: float = 0.02
    estimating_error_sd: float = 0.05        # how far estimators miss the true cost (everyone, incl. us)
    min_margin: float = 0.01                 # never recommend below this markup
    award_rule: str = "lowest"               # "lowest" (Germany) or "second_lowest"
    priced_in_eur: float = 0.0               # risks added to our price (tag price_in)
    open_risks: list[tuple[float, float]] = field(default_factory=list)  # (probability, cost) not covered
    material_change: float = 0.0             # what-if: e.g. +0.10 = material/price level +10 % after bidding
    material_share: float = 0.4              # share of cost that is material
    runs: int = 10_000
    seed: int = 42
    bidders: list[tuple[str, float, float, float, float]] = field(default_factory=list)
    # name, mean markup, markup SD, participation probability, relative market price gap


@dataclass
class BidEstimate:
    name: str
    submissions: int
    percentiles: tuple[float, float, float] | None


@dataclass
class SimResult:
    markups: np.ndarray
    win_prob: np.ndarray
    expected_profit: np.ndarray
    profit_if_win: np.ndarray
    loss_if_win_prob: np.ndarray             # P(profit < 0 | win): the winner's curse
    near_miss_prob: np.ndarray               # lose by less than 1 %
    clear_loss_prob: np.ndarray              # lose by more than 1 %
    best_index: int
    loss_shares: dict[str, float] = field(default_factory=dict)

    bid_estimates: list[BidEstimate] = field(default_factory=list)
    # Per simulated tender, at the recommended markup (for the Monte Carlo charts)
    decisive_bid: np.ndarray | None = None   # the competitor bid we had to beat (lowest, or second lowest)
    best_bid: float = 0.0                    # our bid at the recommended markup
    best_profit: np.ndarray | None = None    # our profit in each run (bid − true cost)
    best_wins: np.ndarray | None = None      # True where we won that run

    @property
    def best_markup(self) -> float:
        return float(self.markups[self.best_index])

    def summary(self, cost_estimate: float, priced_in: float) -> dict:
        i = self.best_index
        bid = cost_estimate * (1 + self.markups[i]) + priced_in
        return {
            "markup": float(self.markups[i]),
            "bid": float(bid),
            "win_prob": float(self.win_prob[i]),
            "expected_profit": float(self.expected_profit[i]),
            "profit_if_win": float(self.profit_if_win[i]),
            "loss_if_win_prob": float(self.loss_if_win_prob[i]),
            "near_miss_prob": float(self.near_miss_prob[i]),
        }


def open_risks_from(risks: list[Risk]) -> tuple[float, list[tuple[float, float]]]:
    """Split findings into (priced-in €, open risks) for the simulation.

    - price_in  -> added to our bid (we are covered, but more expensive)
    - ask / get_quote / document -> handled: answered, quoted or claimable later, so not a cost to us
    - not decided yet (open) or flag -> stays an open risk that may hit our profit
    - dismissed -> not a risk
    """
    priced_in, open_list = 0.0, []
    for r in risks:
        if r.status == "dismissed" or r.cost_if_happens_eur <= 0:
            continue
        if r.status == "approved" and r.tag == "price_in":
            priced_in += r.exposure_eur
        elif r.status == "approved" and r.tag in ("ask", "get_quote", "document"):
            continue
        else:
            open_list.append((r.probability, r.cost_if_happens_eur))
    return priced_in, open_list


def simulate(inp: SimInput, markups: np.ndarray | None = None) -> SimResult:
    rng = np.random.default_rng(inp.seed)
    if markups is None:
        markups = np.round(np.arange(-0.05, 0.2001, 0.005), 4)
    n, c = inp.runs, inp.cost_estimate

    # The true cost of the job in each run
    true_base = c * (1 + rng.normal(0, inp.estimating_error_sd, n))
    true_base *= 1 + inp.material_change * inp.material_share          # what-if: price level after bidding
    risk_cost = np.zeros(n)
    for p, cost in inp.open_risks:                                       # risks that hit us, not priced in
        risk_cost += (rng.random(n) < p) * cost
    true_cost = true_base + risk_cost

    # Competitors bid on the same job, each with their own estimating error and markup
    k = max(inp.n_competitors, 1)
    if len(inp.bidders) > k:
        raise ValueError("Selected bidders exceed the competitor count.")
    comp_err = rng.normal(0, inp.estimating_error_sd, (n, k))
    mean, sd = inp.competitor_markup_mean, inp.competitor_markup_sd
    if inp.bidders:
        remaining = k - len(inp.bidders)
        mean = [b[1] for b in inp.bidders] + [mean] * remaining
        sd = [b[2] for b in inp.bidders] + [sd] * remaining
    comp_markup = rng.normal(mean, sd, (n, k))
    # competitors price the risks they see too: on average the expected open-risk cost
    expected_risk = sum(p * cost for p, cost in inp.open_risks) + inp.priced_in_eur
    comp_bids = (c * (1 + comp_err) + expected_risk) * (1 + comp_markup)
    if inp.bidders:
        comp_bids *= 1 + np.array([b[4] for b in inp.bidders] + [0.] * remaining)
        probability = np.array([b[3] for b in inp.bidders] + [1.] * remaining)
        if np.any(probability < 1):
            comp_bids[rng.random((n, k)) >= probability] = np.inf
    comp_sorted = np.sort(comp_bids, axis=1)
    lowest = comp_sorted[:, 0]
    second = comp_sorted[:, 1] if k > 1 else np.full(n, np.inf)

    win_p, exp_profit, prof_win, loss_win, near, clear = [], [], [], [], [], []
    for m in markups:
        bid = max(c * (1 + m) + inp.priced_in_eur, 1e-9)   # guard: a zero cost must not divide by zero
        if inp.award_rule == "second_lowest":
            # we win if exactly one competitor is cheaper (or, if all are dearer, we'd be lowest and lose)
            wins = (lowest < bid) & (bid <= second)
            gap = np.where(bid < lowest, (lowest - bid) / bid, (bid - second) / bid)
        else:
            wins = bid < lowest
            gap = (bid - lowest) / bid
        profit = bid - true_cost
        pw = wins.mean()
        win_p.append(pw)
        exp_profit.append(float((profit * wins).mean()))
        prof_win.append(float(profit[wins].mean()) if wins.any() else 0.0)
        loss_win.append(float((profit[wins] < 0).mean()) if wins.any() else 0.0)
        lost = ~wins
        near.append(float((lost & (np.abs(gap) < 0.01)).mean()))
        clear.append(float((lost & (np.abs(gap) >= 0.01)).mean()))

    exp_profit = np.array(exp_profit)
    allowed = markups >= inp.min_margin
    best = int(np.argmax(np.where(allowed, exp_profit, -np.inf)))
    shares = {}
    if inp.bidders:
        bid = c * (1 + markups[best]) + inp.priced_in_eur
        # Stable tie ordering reflects the comparisons in the win calculation.
        order = np.argsort(comp_bids, axis=1, kind="stable")
        if inp.award_rule == "second_lowest":
            won = (lowest < bid) & (bid <= second)
            winner = np.where(bid <= lowest, order[:, 0], order[:, min(1, k-1)])
            no_award = ~np.isfinite(lowest)
        else:
            won = bid < lowest
            winner = order[:, 0]
            no_award = np.zeros(n, dtype=bool)
        lost = ~won
        denominator = max(1, lost.sum())
        for j in range(k):
            label = inp.bidders[j][0] if j < len(inp.bidders) else "Other generic bidders (combined)"
            shares[label] = shares.get(label, 0.) + float((lost & ~no_award & (winner == j)).sum() / denominator)
        if no_award.any():
            shares["No award (only our bid)"] = float(no_award.sum() / denominator)
    estimates = []
    for j, prices in enumerate(comp_bids.T):
        submitted = prices[np.isfinite(prices)]
        name = inp.bidders[j][0] if j < len(inp.bidders) else f"Generic bidder {j - len(inp.bidders) + 1}"
        bounds = tuple(np.percentile(submitted, [10, 50, 90])) if submitted.size else None
        estimates.append(BidEstimate(name, submitted.size, bounds))
    # Keep the per-run numbers at the recommended markup, so the app can show the simulated tenders
    best_bid = max(c * (1 + markups[best]) + inp.priced_in_eur, 1e-9)
    if inp.award_rule == "second_lowest":
        best_wins = (lowest < best_bid) & (best_bid <= second)
        decisive = second
    else:
        best_wins = best_bid < lowest
        decisive = lowest
    return SimResult(markups, np.array(win_p), exp_profit, np.array(prof_win), np.array(loss_win),
                     np.array(near), np.array(clear), best, shares, estimates,
                     decisive_bid=decisive, best_bid=float(best_bid),
                     best_profit=best_bid - true_cost, best_wins=best_wins)


if __name__ == "__main__":
    inp = SimInput(cost_estimate=1_000_000, open_risks=[(0.8, 15_000), (0.2, 36_000), (0.5, 10_000)])
    res = simulate(inp)
    s = res.summary(inp.cost_estimate, inp.priced_in_eur)
    print(f"best markup {s['markup']:+.1%}  bid €{s['bid']:,.0f}  win {s['win_prob']:.0%}  "
          f"E[profit] €{s['expected_profit']:,.0f}  profit if win €{s['profit_if_win']:,.0f}  "
          f"loss-making win {s['loss_if_win_prob']:.0%}  near miss {s['near_miss_prob']:.0%}")
    for m in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
        i = int(np.argmin(np.abs(res.markups - m)))
        print(f"  markup {m:+.0%}: win {res.win_prob[i]:.0%}  E[profit] €{res.expected_profit[i]:>9,.0f}  "
              f"loss if win {res.loss_if_win_prob[i]:.0%}")
    # same job, but the open risks are priced in instead
    inp2 = SimInput(cost_estimate=1_000_000, priced_in_eur=0.8 * 15_000 + 0.2 * 36_000 + 0.5 * 10_000)
    s2 = simulate(inp2).summary(inp2.cost_estimate, inp2.priced_in_eur)
    print(f"risks priced in: best markup {s2['markup']:+.1%}  win {s2['win_prob']:.0%}  "
          f"E[profit] €{s2['expected_profit']:,.0f}  loss-making win {s2['loss_if_win_prob']:.0%}")
    inp3 = SimInput(cost_estimate=1_000_000, award_rule="second_lowest")
    s3 = simulate(inp3).summary(inp3.cost_estimate, 0)
    print(f"second-lowest rule: best markup {s3['markup']:+.1%}  win {s3['win_prob']:.0%}")
