from unittest.mock import AsyncMock, MagicMock

import pytest

from app.models.weather import WeatherAlertModel
from app.services.weather_provider import WeatherProviderService


def _mock_nws_client(features):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"features": features}
    client = MagicMock()
    client.get = AsyncMock(return_value=resp)
    return client


@pytest.mark.asyncio
async def test_nws_alert_prefers_ends_over_bulletin_expires():
    svc = WeatherProviderService()
    client = _mock_nws_client(
        [
            {
                "id": "urn:oid:ann-arbor-wwa",
                "properties": {
                    "id": "urn:oid:ann-arbor-wwa",
                    "event": "Winter Weather Advisory",
                    "headline": "Winter Weather Advisory issued December 13 at 12:31PM EST until December 15 at 10:00AM EST by NWS Detroit/Pontiac MI",
                    "severity": "Moderate",
                    "urgency": "Expected",
                    "description": "Snow expected.",
                    "effective": "2026-12-13T12:31:00-05:00",
                    "onset": "2026-12-14T10:00:00-05:00",
                    "ends": "2026-12-15T10:00:00-05:00",
                    "expires": "2026-12-14T04:45:00-05:00",
                },
            }
        ]
    )

    alerts = await svc._fetch_nws_polygon_alerts(client, 42.2808, -83.7430)
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.expires == "2026-12-15T10:00:00-05:00"
    assert alert.ends == "2026-12-15T10:00:00-05:00"
    assert alert.onset == "2026-12-14T10:00:00-05:00"
    assert alert.bulletinExpires == "2026-12-14T04:45:00-05:00"
    assert alert.effective == "2026-12-13T12:31:00-05:00"


@pytest.mark.asyncio
async def test_nws_alert_falls_back_to_expires_when_ends_missing():
    svc = WeatherProviderService()
    client = _mock_nws_client(
        [
            {
                "id": "urn:oid:no-ends",
                "properties": {
                    "id": "urn:oid:no-ends",
                    "event": "Special Weather Statement",
                    "headline": "Special Weather Statement",
                    "severity": "Minor",
                    "urgency": "Expected",
                    "effective": "2026-12-13T18:00:00-05:00",
                    "expires": "2026-12-14T04:45:00-05:00",
                },
            }
        ]
    )

    alerts = await svc._fetch_nws_polygon_alerts(client, 42.2808, -83.7430)
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.expires == "2026-12-14T04:45:00-05:00"
    assert alert.ends is None
    assert alert.bulletinExpires == "2026-12-14T04:45:00-05:00"


def test_weather_alert_model_backward_compatible():
    alert = WeatherAlertModel(
        id="legacy-1",
        event="High Wind Warning",
        headline="High Wind Warning",
        severity="Severe",
        urgency="Immediate",
        effective="2026-12-13T12:00:00-05:00",
        expires="2026-12-14T00:00:00-05:00",
    )
    assert alert.onset is None
    assert alert.ends is None
    assert alert.bulletinExpires is None
