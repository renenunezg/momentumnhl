import pandas as pd
import pytest

from backend.players.pipeline import goalie_form, skater_form


def _games(key, values, **columns):
    return pd.DataFrame(
        [
            {
                key: player,
                "game_id": i,
                "game_date": f"2026-10-{i + 1:02d}",
                **dict(zip(columns, row)),
            }
            for player, rows in values.items()
            for i, row in enumerate(rows)
        ]
    )


def test_skater_form_is_last_ten_games_per_60_less_season_and_needs_eleven():
    # 11 games of 20 minutes at 5v5: one cold game first, then ten at +1 xG.
    logs = _games(
        "player_id",
        {
            7: [(0.0, 2.0, 1200.0)] + [(2.0, 1.0, 1200.0)] * 10,
            8: [(1.0, 0.0, 1200.0)] * 10,
        },
        xgf_5v5=None,
        xga_5v5=None,
        toi_5v5=None,
    )
    out = skater_form(logs)
    assert list(out.index) == [7]  # ten games is the whole season: no value
    assert out[7] == pytest.approx(3.0 - 3.0 * 8 / 11)


def test_goalie_form_is_positive_when_he_allows_fewer_than_expected_lately():
    # Six full games: one bad start, then five allowing a goal under expected;
    # an appearance without ice time does not count as a game.
    logs = _games(
        "goalie_id",
        {"g": [(3.0, 5.0, 3600.0)] + [(3.0, 2.0, 3600.0)] * 5 + [(0.0, 0.0, 0.0)]},
        xga=None,
        ga=None,
        toi=None,
    )
    out = goalie_form(logs)
    assert out["g"] == pytest.approx(1.0 - 3.0 / 6)
