from __future__ import annotations

import json
import sys
import warnings
from typing import Any

from fastapi.testclient import TestClient

from api.main import app

try:
    from sklearn.exceptions import InconsistentVersionWarning

    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except Exception:
    pass


SAMPLE_PAYLOAD: dict[str, Any] = {
    "id": 70172,
    "Gender": "Male",
    "Customer Type": "Loyal Customer",
    "Age": 13,
    "Type of Travel": "Personal Travel",
    "Class": "Eco Plus",
    "Flight Distance": 460,
    "Inflight wifi service": 3,
    "Departure/Arrival time convenient": 4,
    "Ease of Online booking": 3,
    "Gate location": 1,
    "Food and drink": 5,
    "Online boarding": 3,
    "Seat comfort": 5,
    "Inflight entertainment": 5,
    "On-board service": 4,
    "Leg room service": 3,
    "Baggage handling": 4,
    "Checkin service": 4,
    "Inflight service": 5,
    "Cleanliness": 5,
    "Departure Delay in Minutes": 25,
    "Arrival Delay in Minutes": 18,
}


def _body_to_text(body: Any) -> str:
    text = json.dumps(body, ensure_ascii=False)
    return text if len(text) <= 220 else f"{text[:220]}..."


def run_smoke_tests() -> int:
    client = TestClient(app)

    checks = [
        ("GET", "/health", None, 200),
        ("GET", "/schema", None, 200),
        ("POST", "/predict/supervised", SAMPLE_PAYLOAD, 200),
        ("POST", "/predict/unsupervised", SAMPLE_PAYLOAD, 200),
        ("POST", "/predict", SAMPLE_PAYLOAD, 200),
        ("POST", "/predict/supervised", {}, 400),
    ]

    failures = 0

    for method, path, payload, expected_status in checks:
        if method == "GET":
            response = client.get(path)
        else:
            response = client.post(path, json=payload)

        ok = response.status_code == expected_status
        status = "OK" if ok else "FAIL"
        print(f"[{status}] {method} {path} -> {response.status_code} (expected {expected_status})")

        try:
            body = response.json()
        except Exception:
            body = response.text
        print(f"      body: {_body_to_text(body)}")

        if not ok:
            failures += 1

    return failures


if __name__ == "__main__":
    failed = run_smoke_tests()
    if failed > 0:
        print(f"\nSmoke tests failed: {failed}")
        sys.exit(1)
    print("\nSmoke tests passed.")
