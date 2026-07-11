"""
Tests for src/api/main.py
Uses TestClient with a mocked DB connection — no real PostgreSQL required.
"""

import pytest
import sys
import os
from unittest.mock import patch, MagicMock
from datetime import datetime, date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Ensure slowapi is importable before loading the app
os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")
os.environ.setdefault("ALLOWED_ORIGINS", "http://localhost:3000")

from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app, raise_server_exceptions=True)


def _mock_cursor(rows=None, fetchone_val=None):
    """Build a mock psycopg2 cursor."""
    cur = MagicMock()
    cur.fetchall.return_value = rows or []
    cur.fetchone.return_value = fetchone_val or {}
    return cur


def _mock_conn(cur=None):
    conn = MagicMock()
    conn.cursor.return_value = cur or _mock_cursor()
    return conn


# ── /health ───────────────────────────────────────────────────────────────────

class TestHealth:
    def test_returns_ok(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_has_timestamp(self):
        resp = client.get("/health")
        assert "timestamp" in resp.json()


# ── /predictions ──────────────────────────────────────────────────────────────

class TestGetPredictions:
    @patch("src.api.main.get_db")
    def test_returns_predictions_list(self, mock_get_db):
        cur = _mock_cursor(rows=[])
        mock_get_db.return_value = _mock_conn(cur)
        resp = client.get("/predictions")
        assert resp.status_code == 200
        assert "predictions" in resp.json()
        assert "count" in resp.json()

    @patch("src.api.main.get_db")
    def test_sport_filter_accepted(self, mock_get_db):
        cur = _mock_cursor(rows=[])
        mock_get_db.return_value = _mock_conn(cur)
        resp = client.get("/predictions?sport=soccer")
        assert resp.status_code == 200

    def test_days_too_large_rejected(self):
        resp = client.get("/predictions?days=999")
        assert resp.status_code == 422

    def test_days_zero_rejected(self):
        resp = client.get("/predictions?days=0")
        assert resp.status_code == 422

    def test_limit_too_large_rejected(self):
        resp = client.get("/predictions?limit=9999")
        assert resp.status_code == 422

    @patch("src.api.main.get_db")
    def test_confidence_filter_uppercased(self, mock_get_db):
        cur = _mock_cursor(rows=[])
        mock_get_db.return_value = _mock_conn(cur)
        resp = client.get("/predictions?confidence=high")
        assert resp.status_code == 200


# ── /bets/today ───────────────────────────────────────────────────────────────

class TestGetTodaysBets:
    @patch("src.api.main.get_db")
    def test_returns_bets_and_date(self, mock_get_db):
        cur = _mock_cursor(rows=[])
        mock_get_db.return_value = _mock_conn(cur)
        resp = client.get("/bets/today")
        assert resp.status_code == 200
        data = resp.json()
        assert "bets" in data
        assert "date" in data
        assert data["date"] == str(date.today())


# ── /bets/settle ─────────────────────────────────────────────────────────────

class TestSettleBet:
    def test_invalid_result_rejected(self):
        resp = client.post("/bets/settle", json={"bet_id": 1, "result": "push"})
        assert resp.status_code == 400

    @patch("src.api.main.get_db")
    def test_not_found_returns_404(self, mock_get_db):
        cur = _mock_cursor(fetchone_val=None)
        mock_get_db.return_value = _mock_conn(cur)
        resp = client.post("/bets/settle", json={"bet_id": 9999, "result": "won"})
        assert resp.status_code == 404

    @patch("src.api.main.get_db")
    def test_won_settlement(self, mock_get_db):
        bet_row = {"id": 1, "stake_units": "10.0", "odds": "2.5"}
        cur = _mock_cursor(fetchone_val=bet_row)
        mock_get_db.return_value = _mock_conn(cur)
        resp = client.post("/bets/settle", json={"bet_id": 1, "result": "won"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "won"
        assert data["pnl"] == pytest.approx(15.0)  # 10 * (2.5 - 1)

    @patch("src.api.main.get_db")
    def test_lost_settlement(self, mock_get_db):
        bet_row = {"id": 1, "stake_units": "10.0", "odds": "2.5"}
        cur = _mock_cursor(fetchone_val=bet_row)
        mock_get_db.return_value = _mock_conn(cur)
        resp = client.post("/bets/settle", json={"bet_id": 1, "result": "lost"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["pnl"] == pytest.approx(-10.0)


# ── /stats/pnl ────────────────────────────────────────────────────────────────

class TestPnlStats:
    @patch("src.api.main.get_db")
    def test_returns_structure(self, mock_get_db):
        overall_row = {
            "total_bets": 10, "won": 6, "lost": 4, "pending": 0,
            "total_staked": 100.0, "total_pnl": 20.0, "roi_pct": 20.0,
        }
        cur = MagicMock()
        cur.fetchone.return_value = overall_row
        cur.fetchall.return_value = []
        mock_get_db.return_value = _mock_conn(cur)
        resp = client.get("/stats/pnl?days=7")
        assert resp.status_code == 200
        data = resp.json()
        assert "overall" in data
        assert "daily" in data
        assert "by_sport" in data
        assert "by_confidence" in data

    def test_days_too_large_rejected(self):
        resp = client.get("/stats/pnl?days=999")
        assert resp.status_code == 422


# ── /paper/open-bets ─────────────────────────────────────────────────────────

class TestOpenBets:
    @patch("src.api.main.get_db")
    def test_returns_list(self, mock_get_db):
        cur = _mock_cursor(rows=[])
        mock_get_db.return_value = _mock_conn(cur)
        resp = client.get("/paper/open-bets")
        assert resp.status_code == 200
        assert "open_bets" in resp.json()
        assert "count" in resp.json()
