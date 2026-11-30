from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

DATA_DIR = REPO_ROOT / "backend" / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
STATIC_DIR = REPO_ROOT / "backend" / "data_static"

MODEL_VERSION = "nhl-poisson-v2.2"
POLICY_VERSION = "nhl-picks-v3.2"

# Seasons are start years: 2026 is 2026-27. MoneyPuck rows exist from 2008; the
# model needs a rolling window, league means from completed seasons, and the
# backtest.
HISTORY_START_SEASON = 2021
BACKTEST_SEASONS = (2022, 2023, 2024, 2025)

# Since v2.0 a team's strength is its last 50 games at either venue, half
# goals and half MoneyPuck xG, each shrunk by 10 league-average games. These
# are the settings backend/validation.py selected on 2023-24 log loss among
# goal/xG weights, priors and venue pooling, kept with v1's overtime
# treatment. Against the v1 sheet model they lowered 2025-26 log loss by
# 0.022 (95% interval 0.011 to 0.034) and total MAE by 0.053 (0.025 to 0.082).
# Venue windows, recency decay and a rolling league scoring rate did not
# improve on them.
WINDOW_GAMES = 50
PRIOR_GAMES = 10
XG_WEIGHT = 0.5
MIN_WINDOW_GAMES = 10
# Since v2.1 a team on the second night of a back-to-back scores exp(-0.07)
# times its rate and its opponent exp(+0.05) times theirs: Poisson fits on
# the v2 goal rates over 2022-23 to 2025-26 (5,248 games) give -0.071 +/-
# 0.015 and +0.049 +/- 0.015. Fitted on earlier seasons only, they lowered
# 2023-24 log loss by 0.0027 (95% interval 0.0007 to 0.0048); on 2025-26 the
# gain was 0.0011 and its interval included zero. The backtest applies these
# full-sample values, so it is in-sample for these two parameters.
BACK_TO_BACK_OWN_GOALS = -0.07
BACK_TO_BACK_OPPONENT_GOALS = 0.05
GRID_MAX_GOALS = 10
KELLY_FRACTION = 0.10
MIN_PRICE_MULTIPLIER = 1.1

# A game the books quote publishes a market-anchored forecast, as the MLB and
# NFL models do, and picks price that same forecast. Against 2023 to 2025
# ESPN open lines the pure model adds nothing to the de-vigged moneyline (its
# fitted logit weight is 0.02 +/- 0.07), so the win probability is the
# consensus itself, moved only when one team played the day before.
#
# Since v2.2 the shift is the one fitted against the closing line. The open
# under-prices a back-to-back by 0.19 +/- 0.075 logit (3,890 games), but the
# market moves 0.065 +/- 0.004 toward the rested team by the close, and the
# morning partner quote a pick is priced from is already that late: on 113
# live games it moved 1.0 point on average to the close, against 2.2 for the
# ESPN open. Fitted over the ESPN close on 2022-23 to 2025-26 the shift is
# -0.146 +/- 0.063 (by season -0.21, -0.10, -0.24, -0.06), so it is in-sample
# for all four seasons. Replayed at the close, picking every side with
# positive expected value, -0.19 claimed +4.3 percent and returned +2.3 +/-
# 2.9; -0.15 claims +2.7 and returns +2.2 +/- 3.0 on 987 picks, with 58
# picks at -250 or shorter instead of 109. The change makes the stated edge
# honest; it does not raise the return.
BACK_TO_BACK_LOGIT = -0.15
# Since nhl-picks-v3.2 (2026-11-30) a moneyline needs 2 percent expected
# value, not just a positive one. The shift's own standard error (0.063 logit)
# is worth 1.6 percent of value at a -300 favorite and 3.2 at even money, so
# a smaller edge is inside the shift's uncertainty; under v3.1 the -200 and
# shorter picks claimed 0.3 to 1.5 percent. Replayed at the 2022-26 close the
# gate keeps 597 of 987 picks and the same return (+2.3 +/- 4.4 percent
# against +2.2 +/- 3.0). It was set from the shift's uncertainty, not fitted
# to that return, and was Rene's product decision.
MONEYLINE_MIN_EXPECTED_VALUE = 0.02
# The goal total still blends halfway with the market's total; that weight and
# the half-goal gate are Rene's product decision, not fitted estimates, and
# the backtest shows no edge for totals at any setting. Do not retune them
# without Rene's approval. Since v2.1 the market's total is each book's line
# and over/under prices read as the mean of a Poisson goal total (the
# distribution the totals picks are priced on), the median over books. With
# no fitted parameter it beat the bare line at the 2025-26 open (MAE 1.856
# against 1.882), and in the blend it lowered 2025-26 MAE by 0.012 (95%
# interval 0.005 to 0.018); on 2023-24 the gain was 0.002.
MARKET_ANCHOR_W_MODEL = 0.5
# Half a goal on the blended total is the sheet's one-goal rule on the pure
# total, because the blend halves the model's gap to the line. Since v2.1 a
# total also needs positive expected value at its price, as a moneyline does.
TOTAL_MIN_EDGE_GOALS = 0.5
# Partner feeds carry one timestamp for the whole slate; anything older than
# this needs independent public-listing corroboration before it is eligible.
MAX_OFFER_AGE_HOURS = 24

# A partner quote is a closing line only when the feed stamped it this close
# to the scheduled start: three of FanDuel's five-minute restamps. The live
# worker selects the close here and writes one row to nhl.closing_lines.
CLOSING_LINE_MINUTES = 15

SITE_TIME_ZONE = "America/Los_Angeles"
