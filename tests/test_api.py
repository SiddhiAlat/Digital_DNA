"""Test FastAPI REST endpoints (Section 12.3 & 15)."""

import pytest
from fastapi.testclient import TestClient

from digitaldna.app.api import api_app

client = TestClient(api_app)


def test_api_health():
    """Verify /health returns 200 and expected schema."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "Digital DNA" in data["model_version"]


def test_api_intervention_flow():
    """Verify POST and GET /interventions."""
    payload = {
        "enrol_key": "AAA_2013B_9999",
        "week": 4,
        "teacher_id": "Prof. Test",
        "action_type": "email",
        "notes": "Test intervention note",
        "follow_up_week": 6,
    }
    post_resp = client.post("/interventions", json=payload)
    assert post_resp.status_code == 200
    data = post_resp.json()
    assert data["enrol_key"] == "AAA_2013B_9999"
    assert "intervention_id" in data

    get_resp = client.get(f"/interventions?enrol_key=AAA_2013B_9999")
    assert get_resp.status_code == 200
    records = get_resp.json()
    assert len(records) >= 1
    assert records[0]["action_type"] == "email"
