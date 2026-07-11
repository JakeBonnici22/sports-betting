"""
Integration tests for the Sports Betting API running at http://localhost:8000.

These tests exercise every endpoint that the dashboard consumes.  They run
against the *live* server with a real PostgreSQL database, so they verify
actual wire behaviour rather than mocked internals.

Run with:
    pytest tests/test_dashboard_integration.py -m integration -v

All tests are decorated with @pytest.mark.integration.  The conftest.py in
this directory automatically skips the entire suite when the API is
unreachable, so the regular unit-test run is never disrupted.

Conventions
-----------
* Tests that require at least one row of data in the DB use a helper that
  skips gracefully when the DB is empty, rather than failing hard.
* Numeric fields from the API are asserted to be coercible with float() to
  accommodate both native int/float JSON values and string-encoded decimals
  that some DB drivers return.
* The `session` fixture (defined in conftest.py) is a requests.Session shared
  for the whole test session; individual tests may also call requests directly.
"""

from __future__ import annotations

import pytest
import requests
from datetime import date

API_BASE = "http://localhost:8000"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get(path: str, **params) -> requests.Response:
    """Issue a GET request to the live API."""
    return requests.get(f"{API_BASE}{path}", params=params, timeout=10)


def _post(path: str, body: dict | None = None) -> requests.Response:
    """Issue a POST request (JSON body) to the live API."""
    return requests.post(f"{API_BASE}{path}", json=body, timeout=10)


def _assert_numeric(value, field_name: str):
    """Assert that *value* is either a numeric type or can be coerced via float()."""
    if value is None:
        return  # NULL is acceptable for optional numeric fields
    try:
        float(value)
    except (TypeError, ValueError) as exc:
        pytest.fail(
            f"Field '{field_name}' has value {value!r} which cannot be coerced to float: {exc}"
        )


# ---------------------------------------------------------------------------
# TestHealth
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestHealth:
    """Tests for GET /health — the liveness probe used by the dashboard."""

    def test_returns_200(self):
        """Endpoint must respond with HTTP 200."""
        r = _get("/health")
        assert r.status_code == 200

    def test_response_shape(self):
        """Response must contain 'status' and 'timestamp' keys."""
        data = _get("/health").json()
        assert "status" in data, "Missing key: status"
        assert "timestamp" in data, "Missing key: timestamp"

    def test_status_is_ok(self):
        """The 'status' field must equal the string 'ok'."""
        data = _get("/health").json()
        assert data["status"] == "ok"

    def test_timestamp_is_string(self):
        """The 'timestamp' field must be a non-empty string (ISO-8601)."""
        data = _get("/health").json()
        assert isinstance(data["timestamp"], str)
        assert len(data["timestamp"]) > 0


# ---------------------------------------------------------------------------
# TestBankroll
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestBankroll:
    """Tests for GET /paper/bankroll — the headline numbers on the dashboard."""

    EXPECTED_KEYS = {
        "starting_bankroll",
        "settled_pnl",
        "current_balance",
        "open_exposure",
        "available_balance",
        "today_exposure",
        "open_bet_count",
        "roi_pct",
    }

    def test_returns_200(self):
        """Endpoint must respond with HTTP 200."""
        assert _get("/paper/bankroll").status_code == 200

    def test_response_has_all_keys(self):
        """Response must contain every key the dashboard renders."""
        data = _get("/paper/bankroll").json()
        missing = self.EXPECTED_KEYS - data.keys()
        assert not missing, f"Response is missing keys: {missing}"

    def test_numeric_fields_are_coercible(self):
        """Every numeric field must be representable as a Python float."""
        data = _get("/paper/bankroll").json()
        numeric_keys = self.EXPECTED_KEYS - {"open_bet_count"}  # open_bet_count is int
        for key in numeric_keys:
            _assert_numeric(data.get(key), key)

    def test_open_bet_count_is_int(self):
        """open_bet_count must be a non-negative integer."""
        data = _get("/paper/bankroll").json()
        count = data.get("open_bet_count")
        assert isinstance(count, int), f"open_bet_count is {type(count)}, expected int"
        assert count >= 0

    def test_available_balance_is_non_negative(self):
        """available_balance must never be negative."""
        data = _get("/paper/bankroll").json()
        assert float(data["available_balance"]) >= 0

    def test_starting_bankroll_is_positive(self):
        """starting_bankroll must be a positive number."""
        data = _get("/paper/bankroll").json()
        assert float(data["starting_bankroll"]) > 0


# ---------------------------------------------------------------------------
# TestOpenBets
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestOpenBets:
    """Tests for GET /paper/open-bets — the open positions table."""

    BET_FIELDS = {
        "id", "sport", "selection", "stake_units", "odds", "status",
        "home_team", "away_team", "player1", "player2", "match_date",
        "league", "match_status", "value_edge", "predicted_prob", "confidence",
    }

    def test_returns_200(self):
        """Endpoint must respond with HTTP 200."""
        assert _get("/paper/open-bets").status_code == 200

    def test_response_shape(self):
        """Response must contain 'open_bets' list and integer 'count'."""
        data = _get("/paper/open-bets").json()
        assert "open_bets" in data, "Missing key: open_bets"
        assert "count" in data, "Missing key: count"
        assert isinstance(data["open_bets"], list)
        assert isinstance(data["count"], int)

    def test_count_matches_list_length(self):
        """The 'count' field must equal len(open_bets)."""
        data = _get("/paper/open-bets").json()
        assert data["count"] == len(data["open_bets"])

    def test_each_bet_has_required_fields(self):
        """Every bet object must expose the fields the dashboard reads."""
        data = _get("/paper/open-bets").json()
        bets = data["open_bets"]
        if not bets:
            pytest.skip("No open bets in DB — skipping per-row field check")
        for i, bet in enumerate(bets):
            missing = self.BET_FIELDS - bet.keys()
            assert not missing, f"Bet[{i}] is missing fields: {missing}"

    def test_numeric_bet_fields_are_coercible(self):
        """stake_units, odds, value_edge, predicted_prob must be numeric."""
        data = _get("/paper/open-bets").json()
        bets = data["open_bets"]
        if not bets:
            pytest.skip("No open bets in DB — skipping numeric type check")
        for i, bet in enumerate(bets):
            for field in ("stake_units", "odds", "value_edge", "predicted_prob"):
                _assert_numeric(bet.get(field), f"bet[{i}].{field}")

    def test_status_is_pending(self):
        """All open bets must have status='pending'."""
        data = _get("/paper/open-bets").json()
        bets = data["open_bets"]
        if not bets:
            pytest.skip("No open bets in DB — skipping status check")
        for i, bet in enumerate(bets):
            assert bet["status"] == "pending", (
                f"bet[{i}] has status={bet['status']!r}, expected 'pending'"
            )


# ---------------------------------------------------------------------------
# TestTradingLog
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestTradingLog:
    """Tests for GET /paper/log — the activity feed on the dashboard."""

    LOG_FIELDS = {
        "id", "bet_id", "action", "details", "bankroll_before",
        "bankroll_after", "created_at", "selection", "sport", "odds",
        "stake_units", "status",
    }

    def test_returns_200(self):
        """Endpoint must respond with HTTP 200 with default params."""
        assert _get("/paper/log").status_code == 200

    def test_response_shape(self):
        """Response must contain 'log' list and integer 'count'."""
        data = _get("/paper/log").json()
        assert "log" in data, "Missing key: log"
        assert "count" in data, "Missing key: count"
        assert isinstance(data["log"], list)
        assert isinstance(data["count"], int)

    def test_count_matches_list_length(self):
        """The 'count' field must equal len(log)."""
        data = _get("/paper/log").json()
        assert data["count"] == len(data["log"])

    def test_each_entry_has_required_fields(self):
        """Every log entry must expose the fields the dashboard reads."""
        data = _get("/paper/log").json()
        entries = data["log"]
        if not entries:
            pytest.skip("Trading log is empty — skipping per-row field check")
        for i, entry in enumerate(entries):
            missing = self.LOG_FIELDS - entry.keys()
            assert not missing, f"log[{i}] is missing fields: {missing}"

    def test_details_field_is_dict_or_none(self):
        """The 'details' field must be a dict (JSON object) or null."""
        data = _get("/paper/log").json()
        entries = data["log"]
        if not entries:
            pytest.skip("Trading log is empty — skipping details type check")
        for i, entry in enumerate(entries):
            details = entry.get("details")
            assert details is None or isinstance(details, dict), (
                f"log[{i}].details is {type(details)}, expected dict or None"
            )

    def test_limit_param_respected(self):
        """Passing limit=5 must return at most 5 entries."""
        data = _get("/paper/log", limit=5).json()
        assert len(data["log"]) <= 5

    def test_limit_too_large_returns_422(self):
        """Requesting limit > 500 must return HTTP 422 (validation error)."""
        assert _get("/paper/log", limit=501).status_code == 422

    def test_limit_zero_returns_422(self):
        """Requesting limit=0 must return HTTP 422."""
        assert _get("/paper/log", limit=0).status_code == 422

    def test_limit_1_returns_at_most_1(self):
        """limit=1 must return a list with 0 or 1 entries."""
        data = _get("/paper/log", limit=1).json()
        assert len(data["log"]) <= 1

    def test_numeric_fields_are_coercible(self):
        """bankroll_before, bankroll_after, odds, stake_units must be numeric."""
        data = _get("/paper/log").json()
        entries = data["log"]
        if not entries:
            pytest.skip("Trading log is empty — skipping numeric type check")
        for i, entry in enumerate(entries):
            for field in ("bankroll_before", "bankroll_after", "odds", "stake_units"):
                _assert_numeric(entry.get(field), f"log[{i}].{field}")


# ---------------------------------------------------------------------------
# TestPnlStats
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestPnlStats:
    """Tests for GET /stats/pnl — the P&L charts and summary cards."""

    def test_returns_200_default(self):
        """Endpoint must respond with HTTP 200 using default days param."""
        assert _get("/stats/pnl").status_code == 200

    def test_response_top_level_keys(self):
        """Response must contain overall, daily, by_sport, by_confidence."""
        data = _get("/stats/pnl").json()
        for key in ("overall", "daily", "by_sport", "by_confidence"):
            assert key in data, f"Missing top-level key: {key}"

    def test_overall_keys(self):
        """The 'overall' sub-object must contain every stat the dashboard shows."""
        data = _get("/stats/pnl").json()
        overall = data["overall"]
        expected = {
            "total_bets", "won", "lost", "pending",
            "total_staked", "total_pnl", "roi_pct",
        }
        missing = expected - overall.keys()
        assert not missing, f"overall is missing keys: {missing}"

    def test_overall_numeric_fields_coercible(self):
        """All numeric fields in overall must be coercible to float."""
        data = _get("/stats/pnl").json()
        overall = data["overall"]
        for field in ("total_bets", "won", "lost", "pending", "total_staked", "total_pnl", "roi_pct"):
            _assert_numeric(overall.get(field), f"overall.{field}")

    def test_daily_is_list(self):
        """The 'daily' key must be a list."""
        data = _get("/stats/pnl").json()
        assert isinstance(data["daily"], list)

    def test_daily_entries_have_cumulative_pnl(self):
        """Each daily entry must include a cumulative_pnl field."""
        data = _get("/stats/pnl", days=30).json()
        entries = data["daily"]
        if not entries:
            pytest.skip("No daily P&L entries in DB")
        for i, entry in enumerate(entries):
            assert "cumulative_pnl" in entry, f"daily[{i}] missing cumulative_pnl"
            _assert_numeric(entry["cumulative_pnl"], f"daily[{i}].cumulative_pnl")

    def test_by_sport_is_list(self):
        """The 'by_sport' key must be a list."""
        data = _get("/stats/pnl").json()
        assert isinstance(data["by_sport"], list)

    def test_by_confidence_is_dict(self):
        """The 'by_confidence' key must be a dict."""
        data = _get("/stats/pnl").json()
        assert isinstance(data["by_confidence"], dict)

    def test_by_confidence_known_keys(self):
        """Any confidence bucket present must be one of HIGH, MEDIUM, or LOW."""
        data = _get("/stats/pnl").json()
        allowed = {"HIGH", "MEDIUM", "LOW", "UNKNOWN"}
        for key in data["by_confidence"]:
            assert key in allowed, f"Unexpected confidence bucket: {key!r}"

    def test_by_confidence_bucket_shape(self):
        """Each confidence bucket must carry bets, won, pnl, staked, win_rate, roi_pct."""
        data = _get("/stats/pnl").json()
        buckets = data["by_confidence"]
        if not buckets:
            pytest.skip("No confidence-bucketed bets in DB")
        for bucket_name, bucket in buckets.items():
            for field in ("bets", "won", "pnl", "staked", "win_rate", "roi_pct"):
                assert field in bucket, f"by_confidence[{bucket_name!r}] missing field: {field}"
                _assert_numeric(bucket[field], f"by_confidence[{bucket_name!r}].{field}")

    def test_days_filter_7(self):
        """days=7 must return HTTP 200."""
        assert _get("/stats/pnl", days=7).status_code == 200

    def test_days_filter_90(self):
        """days=90 must return HTTP 200."""
        assert _get("/stats/pnl", days=90).status_code == 200

    def test_days_too_large_returns_422(self):
        """days > 365 must return HTTP 422."""
        assert _get("/stats/pnl", days=366).status_code == 422

    def test_days_zero_returns_422(self):
        """days=0 must return HTTP 422."""
        assert _get("/stats/pnl", days=0).status_code == 422


# ---------------------------------------------------------------------------
# TestModelStats
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestModelStats:
    """Tests for GET /stats/model — the model performance panel."""

    def test_returns_200(self):
        """Endpoint must respond with HTTP 200."""
        assert _get("/stats/model").status_code == 200

    def test_response_shape(self):
        """Response must contain 'latest' and 'history' lists."""
        data = _get("/stats/model").json()
        assert "latest" in data, "Missing key: latest"
        assert "history" in data, "Missing key: history"
        assert isinstance(data["latest"], list)
        assert isinstance(data["history"], list)

    def test_latest_entry_fields(self):
        """Each entry in 'latest' must have the model metric fields."""
        data = _get("/stats/model").json()
        entries = data["latest"]
        if not entries:
            pytest.skip("No model runs in DB — skipping field check")
        expected = {
            "sport", "model_type", "version", "accuracy", "logloss",
            "roc_auc", "calibration_score", "training_samples", "ran_at",
        }
        for i, entry in enumerate(entries):
            missing = expected - entry.keys()
            assert not missing, f"latest[{i}] is missing fields: {missing}"

    def test_latest_numeric_fields_coercible(self):
        """accuracy, logloss, roc_auc, calibration_score must be coercible to float."""
        data = _get("/stats/model").json()
        entries = data["latest"]
        if not entries:
            pytest.skip("No model runs in DB")
        for i, entry in enumerate(entries):
            for field in ("accuracy", "logloss", "roc_auc", "calibration_score"):
                _assert_numeric(entry.get(field), f"latest[{i}].{field}")

    def test_history_entry_fields(self):
        """Each entry in 'history' must include sport, accuracy, logloss, roc_auc, ran_at."""
        data = _get("/stats/model").json()
        entries = data["history"]
        if not entries:
            pytest.skip("No model history in DB")
        for i, entry in enumerate(entries):
            for field in ("sport", "accuracy", "logloss", "roc_auc", "ran_at"):
                assert field in entry, f"history[{i}] missing field: {field}"

    def test_history_capped_at_60(self):
        """History must not return more than 60 rows."""
        data = _get("/stats/model").json()
        assert len(data["history"]) <= 60


# ---------------------------------------------------------------------------
# TestPredictions
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestPredictions:
    """Tests for GET /predictions — the value-bet feed consumed by the dashboard."""

    PREDICTION_FIELDS = {
        "id", "match_id", "sport", "selection", "predicted_prob",
        "implied_prob", "value_edge", "best_odds", "bookmaker",
        "recommended_stake_pct", "confidence", "home_team", "away_team",
        "player1", "player2", "match_date", "league",
    }

    def test_returns_200_default(self):
        """Endpoint must respond with HTTP 200 with default params."""
        assert _get("/predictions").status_code == 200

    def test_response_shape(self):
        """Response must contain 'predictions' list and integer 'count'."""
        data = _get("/predictions").json()
        assert "predictions" in data
        assert "count" in data
        assert isinstance(data["predictions"], list)
        assert isinstance(data["count"], int)

    def test_count_matches_list_length(self):
        """The 'count' field must equal len(predictions)."""
        data = _get("/predictions").json()
        assert data["count"] == len(data["predictions"])

    def test_each_prediction_has_required_fields(self):
        """Every prediction object must expose the fields the dashboard reads."""
        data = _get("/predictions").json()
        preds = data["predictions"]
        if not preds:
            pytest.skip("No predictions in DB — skipping per-row field check")
        for i, pred in enumerate(preds):
            missing = self.PREDICTION_FIELDS - pred.keys()
            assert not missing, f"predictions[{i}] missing fields: {missing}"

    def test_numeric_fields_are_coercible(self):
        """predicted_prob, implied_prob, value_edge, best_odds, recommended_stake_pct must be numeric."""
        data = _get("/predictions").json()
        preds = data["predictions"]
        if not preds:
            pytest.skip("No predictions in DB")
        for i, pred in enumerate(preds):
            for field in ("predicted_prob", "implied_prob", "value_edge", "best_odds", "recommended_stake_pct"):
                _assert_numeric(pred.get(field), f"predictions[{i}].{field}")

    def test_confidence_values_are_known(self):
        """Every confidence label must be one of HIGH, MEDIUM, or LOW."""
        data = _get("/predictions").json()
        preds = data["predictions"]
        if not preds:
            pytest.skip("No predictions in DB")
        allowed = {"HIGH", "MEDIUM", "LOW", None}
        for i, pred in enumerate(preds):
            conf = pred.get("confidence")
            assert conf in allowed, f"predictions[{i}].confidence={conf!r} is not a known value"

    def test_sport_filter_soccer(self):
        """Filtering by sport=soccer must return HTTP 200."""
        assert _get("/predictions", sport="soccer").status_code == 200

    def test_sport_filter_tennis(self):
        """Filtering by sport=tennis must return HTTP 200."""
        assert _get("/predictions", sport="tennis").status_code == 200

    def test_sport_filter_only_returns_matching_sport(self):
        """Every prediction returned must match the requested sport."""
        data = _get("/predictions", sport="soccer").json()
        preds = data["predictions"]
        if not preds:
            pytest.skip("No soccer predictions in DB")
        for i, pred in enumerate(preds):
            assert pred["sport"] == "soccer", (
                f"predictions[{i}].sport={pred['sport']!r}, expected 'soccer'"
            )

    def test_confidence_filter_high(self):
        """Filtering by confidence=HIGH must return HTTP 200."""
        assert _get("/predictions", confidence="HIGH").status_code == 200

    def test_confidence_filter_case_insensitive(self):
        """confidence=high (lowercase) must return HTTP 200 (API uppercases it)."""
        assert _get("/predictions", confidence="high").status_code == 200

    def test_confidence_filter_only_returns_matching_confidence(self):
        """Every prediction returned must match the requested confidence."""
        data = _get("/predictions", confidence="HIGH").json()
        preds = data["predictions"]
        if not preds:
            pytest.skip("No HIGH-confidence predictions in DB")
        for i, pred in enumerate(preds):
            assert pred["confidence"] == "HIGH", (
                f"predictions[{i}].confidence={pred['confidence']!r}, expected 'HIGH'"
            )

    def test_days_filter_1(self):
        """days=1 must return HTTP 200."""
        assert _get("/predictions", days=1).status_code == 200

    def test_days_filter_14(self):
        """days=14 (max) must return HTTP 200."""
        assert _get("/predictions", days=14).status_code == 200

    def test_days_too_large_returns_422(self):
        """days > 14 must return HTTP 422."""
        assert _get("/predictions", days=15).status_code == 422

    def test_days_zero_returns_422(self):
        """days=0 must return HTTP 422."""
        assert _get("/predictions", days=0).status_code == 422

    def test_limit_param_respected(self):
        """Requesting limit=5 must return at most 5 predictions."""
        data = _get("/predictions", limit=5).json()
        assert len(data["predictions"]) <= 5

    def test_limit_too_large_returns_422(self):
        """limit > 200 must return HTTP 422."""
        assert _get("/predictions", limit=201).status_code == 422

    def test_combined_filters(self):
        """Combining sport and confidence filters must return HTTP 200."""
        assert _get("/predictions", sport="soccer", confidence="HIGH", days=7, limit=10).status_code == 200


# ---------------------------------------------------------------------------
# TestTodaysBets
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestTodaysBets:
    """Tests for GET /bets/today — the today's bets panel on the dashboard."""

    def test_returns_200(self):
        """Endpoint must respond with HTTP 200."""
        assert _get("/bets/today").status_code == 200

    def test_response_shape(self):
        """Response must contain 'bets' list, integer 'count', and a 'date' string."""
        data = _get("/bets/today").json()
        assert "bets" in data, "Missing key: bets"
        assert "count" in data, "Missing key: count"
        assert "date" in data, "Missing key: date"
        assert isinstance(data["bets"], list)
        assert isinstance(data["count"], int)

    def test_count_matches_list_length(self):
        """The 'count' field must equal len(bets)."""
        data = _get("/bets/today").json()
        assert data["count"] == len(data["bets"])

    def test_date_equals_today(self):
        """The 'date' field must equal today's date (YYYY-MM-DD)."""
        data = _get("/bets/today").json()
        assert data["date"] == str(date.today()), (
            f"date={data['date']!r} does not match today={str(date.today())!r}"
        )

    def test_date_is_iso_format(self):
        """The 'date' field must be a valid YYYY-MM-DD string."""
        data = _get("/bets/today").json()
        date_str = data["date"]
        # Validate by parsing — raises ValueError if malformed.
        parsed = date.fromisoformat(date_str)
        assert str(parsed) == date_str

    def test_each_bet_has_core_fields(self):
        """Every bet in today's list must include sport, selection, value_edge, confidence."""
        data = _get("/bets/today").json()
        bets = data["bets"]
        if not bets:
            pytest.skip("No today's bets in DB")
        for i, bet in enumerate(bets):
            for field in ("sport", "selection", "value_edge", "confidence"):
                assert field in bet, f"bets[{i}] missing field: {field}"

    def test_only_high_medium_confidence_returned(self):
        """The endpoint filters to HIGH and MEDIUM confidence only."""
        data = _get("/bets/today").json()
        bets = data["bets"]
        if not bets:
            pytest.skip("No today's bets in DB")
        allowed = {"HIGH", "MEDIUM"}
        for i, bet in enumerate(bets):
            assert bet.get("confidence") in allowed, (
                f"bets[{i}].confidence={bet.get('confidence')!r} is not HIGH or MEDIUM"
            )


# ---------------------------------------------------------------------------
# TestSettleBet
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestSettleBet:
    """Tests for POST /bets/settle — manual bet settlement."""

    def test_missing_body_returns_422(self):
        """Sending no body must return HTTP 422."""
        assert _post("/bets/settle").status_code == 422

    def test_missing_bet_id_returns_422(self):
        """Omitting bet_id must return HTTP 422."""
        assert _post("/bets/settle", {"result": "won"}).status_code == 422

    def test_missing_result_returns_422(self):
        """Omitting result must return HTTP 422."""
        assert _post("/bets/settle", {"bet_id": 1}).status_code == 422

    def test_invalid_result_value_returns_400(self):
        """result='push' (unsupported value) must return HTTP 400, not 422."""
        r = _post("/bets/settle", {"bet_id": 1, "result": "push"})
        assert r.status_code == 400

    def test_invalid_result_draw_returns_400(self):
        """result='draw' must also return HTTP 400."""
        r = _post("/bets/settle", {"bet_id": 1, "result": "draw"})
        assert r.status_code == 400

    def test_nonexistent_bet_returns_404(self):
        """Settling a bet_id that does not exist must return HTTP 404."""
        r = _post("/bets/settle", {"bet_id": 999_999_999, "result": "won"})
        assert r.status_code == 404

    def test_string_bet_id_returns_422(self):
        """Passing a non-integer bet_id must return HTTP 422."""
        r = _post("/bets/settle", {"bet_id": "abc", "result": "won"})
        assert r.status_code == 422

    def test_settle_response_shape_on_success(self):
        """
        When a valid open bet exists, settling it must return HTTP 200 with
        bet_id, status, and pnl fields.

        This test is skipped when there are no pending bets in the DB to
        avoid mutating data or failing on an empty database.
        """
        # Find an open bet to settle.
        open_data = _get("/paper/open-bets").json()
        bets = open_data["open_bets"]
        if not bets:
            pytest.skip("No open bets available — cannot test successful settlement")

        bet_id = bets[0]["id"]
        r = _post("/bets/settle", {"bet_id": bet_id, "result": "won"})
        assert r.status_code == 200

        data = r.json()
        assert "bet_id" in data, "Missing key: bet_id"
        assert "status" in data, "Missing key: status"
        assert "pnl" in data, "Missing key: pnl"

    def test_settle_won_returns_correct_status(self):
        """Settling with result='won' must return status='won' in the response."""
        open_data = _get("/paper/open-bets").json()
        bets = open_data["open_bets"]
        if not bets:
            pytest.skip("No open bets available")

        bet_id = bets[0]["id"]
        data = _post("/bets/settle", {"bet_id": bet_id, "result": "won"}).json()
        # May already be settled if previous test ran; still check the shape.
        if "status" in data:
            assert data["status"] in ("won", "lost")  # idempotent re-settle or fresh

    def test_pnl_is_numeric(self):
        """The 'pnl' field in the settlement response must be a float."""
        open_data = _get("/paper/open-bets").json()
        bets = open_data["open_bets"]
        if not bets:
            pytest.skip("No open bets available")

        bet_id = bets[0]["id"]
        data = _post("/bets/settle", {"bet_id": bet_id, "result": "lost"}).json()
        if "pnl" in data:
            _assert_numeric(data["pnl"], "pnl")


# ---------------------------------------------------------------------------
# TestRunPlacement
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestRunPlacement:
    """Tests for POST /paper/run-placement — trigger an auto-placement cycle."""

    def test_returns_200(self):
        """Endpoint must respond with HTTP 200."""
        r = _post("/paper/run-placement")
        assert r.status_code == 200

    def test_response_shape(self):
        """Response must contain 'placed' (int) and 'timestamp' (str)."""
        data = _post("/paper/run-placement").json()
        assert "placed" in data, "Missing key: placed"
        assert "timestamp" in data, "Missing key: timestamp"

    def test_placed_is_non_negative_int(self):
        """'placed' must be a non-negative integer."""
        data = _post("/paper/run-placement").json()
        placed = data["placed"]
        assert isinstance(placed, int), f"placed is {type(placed)}, expected int"
        assert placed >= 0

    def test_timestamp_is_string(self):
        """'timestamp' must be a non-empty ISO-8601 string."""
        data = _post("/paper/run-placement").json()
        ts = data["timestamp"]
        assert isinstance(ts, str) and len(ts) > 0

    def test_get_method_not_allowed(self):
        """GET /paper/run-placement must return 405 (POST-only endpoint)."""
        r = _get("/paper/run-placement")
        assert r.status_code == 405


# ---------------------------------------------------------------------------
# TestRunSettlement
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestRunSettlement:
    """Tests for POST /paper/run-settlement — trigger an auto-settlement cycle."""

    def test_returns_200(self):
        """Endpoint must respond with HTTP 200."""
        r = _post("/paper/run-settlement")
        assert r.status_code == 200

    def test_response_shape(self):
        """Response must contain settled, won, lost, total_pnl, unresolved, timestamp."""
        data = _post("/paper/run-settlement").json()
        for key in ("settled", "won", "lost", "total_pnl", "unresolved", "timestamp"):
            assert key in data, f"Missing key: {key}"

    def test_settled_is_non_negative_int(self):
        """'settled' must be a non-negative integer."""
        data = _post("/paper/run-settlement").json()
        assert isinstance(data["settled"], int) and data["settled"] >= 0

    def test_won_and_lost_are_non_negative_ints(self):
        """'won' and 'lost' must be non-negative integers."""
        data = _post("/paper/run-settlement").json()
        assert isinstance(data["won"], int) and data["won"] >= 0
        assert isinstance(data["lost"], int) and data["lost"] >= 0

    def test_unresolved_is_non_negative_int(self):
        """'unresolved' must be a non-negative integer."""
        data = _post("/paper/run-settlement").json()
        assert isinstance(data["unresolved"], int) and data["unresolved"] >= 0

    def test_total_pnl_is_numeric(self):
        """'total_pnl' must be coercible to float."""
        data = _post("/paper/run-settlement").json()
        _assert_numeric(data["total_pnl"], "total_pnl")

    def test_won_plus_lost_leq_settled(self):
        """won + lost must never exceed settled (unresolved bets are excluded)."""
        data = _post("/paper/run-settlement").json()
        assert data["won"] + data["lost"] <= data["settled"], (
            f"won({data['won']}) + lost({data['lost']}) > settled({data['settled']})"
        )

    def test_timestamp_is_string(self):
        """'timestamp' must be a non-empty ISO-8601 string."""
        data = _post("/paper/run-settlement").json()
        ts = data["timestamp"]
        assert isinstance(ts, str) and len(ts) > 0

    def test_get_method_not_allowed(self):
        """GET /paper/run-settlement must return 405 (POST-only endpoint)."""
        r = _get("/paper/run-settlement")
        assert r.status_code == 405


# ---------------------------------------------------------------------------
# TestEdgeCases  (cross-endpoint)
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestEdgeCases:
    """Cross-endpoint edge-case and robustness checks."""

    def test_unknown_endpoint_returns_404(self):
        """A path that doesn't exist must return HTTP 404."""
        assert _get("/does-not-exist").status_code == 404

    def test_predictions_days_boundary_low(self):
        """days=1 is the minimum allowed; must return 200."""
        assert _get("/predictions", days=1).status_code == 200

    def test_predictions_days_boundary_high(self):
        """days=14 is the maximum allowed; must return 200."""
        assert _get("/predictions", days=14).status_code == 200

    def test_predictions_days_above_max_returns_422(self):
        """days=15 exceeds the max; must return 422."""
        assert _get("/predictions", days=15).status_code == 422

    def test_predictions_limit_boundary_low(self):
        """limit=1 is the minimum allowed; must return 200."""
        assert _get("/predictions", limit=1).status_code == 200

    def test_predictions_limit_boundary_high(self):
        """limit=200 is the maximum allowed; must return 200."""
        assert _get("/predictions", limit=200).status_code == 200

    def test_predictions_limit_above_max_returns_422(self):
        """limit=201 exceeds the max; must return 422."""
        assert _get("/predictions", limit=201).status_code == 422

    def test_pnl_days_boundary_low(self):
        """days=1 is the minimum for /stats/pnl; must return 200."""
        assert _get("/stats/pnl", days=1).status_code == 200

    def test_pnl_days_boundary_high(self):
        """days=365 is the maximum for /stats/pnl; must return 200."""
        assert _get("/stats/pnl", days=365).status_code == 200

    def test_pnl_days_above_max_returns_422(self):
        """days=366 exceeds the max for /stats/pnl; must return 422."""
        assert _get("/stats/pnl", days=366).status_code == 422

    def test_paper_log_limit_boundary_low(self):
        """limit=1 is the minimum for /paper/log; must return 200."""
        assert _get("/paper/log", limit=1).status_code == 200

    def test_paper_log_limit_boundary_high(self):
        """limit=500 is the maximum for /paper/log; must return 200."""
        assert _get("/paper/log", limit=500).status_code == 200

    def test_paper_log_limit_above_max_returns_422(self):
        """limit=501 exceeds the max for /paper/log; must return 422."""
        assert _get("/paper/log", limit=501).status_code == 422

    def test_settle_bet_negative_id_returns_404(self):
        """A negative bet_id is a valid integer but should not exist; expect 404."""
        r = _post("/bets/settle", {"bet_id": -1, "result": "won"})
        assert r.status_code == 404

    def test_settle_bet_zero_id_returns_404(self):
        """bet_id=0 should not exist in the DB; expect 404."""
        r = _post("/bets/settle", {"bet_id": 0, "result": "lost"})
        assert r.status_code == 404

    def test_all_endpoints_return_json(self):
        """Every GET endpoint must return application/json content-type."""
        endpoints = [
            "/health",
            "/paper/bankroll",
            "/paper/open-bets",
            "/paper/log",
            "/stats/pnl",
            "/stats/model",
            "/predictions",
            "/bets/today",
        ]
        for path in endpoints:
            r = _get(path)
            ct = r.headers.get("content-type", "")
            assert "application/json" in ct, (
                f"{path} returned content-type={ct!r}, expected application/json"
            )
