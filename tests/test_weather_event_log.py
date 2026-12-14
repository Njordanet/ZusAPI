from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.config import settings
from app.services.snowfall_service import SnowfallService
from app.services.weather_event_log import WeatherEventLog

NOW = datetime(2026, 12, 13, 23, tzinfo=timezone.utc)


def _alert(alert_id, event="Winter Weather Advisory", refs=(), same=("026161",), ugc=("MIZ075",), msg="Alert", geom=None):
    return {
        "id": f"https://api.weather.gov/alerts/{alert_id}",
        "geometry": geom,
        "properties": {
            "id": alert_id,
            "event": event,
            "messageType": msg,
            "severity": "Moderate",
            "senderName": "NWS Detroit/Pontiac MI",
            "headline": f"{event} issued",
            "areaDesc": "Washtenaw; Livingston",
            "geocode": {"SAME": list(same), "UGC": list(ugc)},
            "sent": "2026-12-13T12:31:00-05:00",
            "onset": "2026-12-14T10:00:00-05:00",
            "ends": "2026-12-15T10:00:00-05:00",
            "expires": "2026-12-14T04:45:00-05:00",
            "references": [{"identifier": r, "sent": f"2026-12-13T0{i}:00:00-05:00"} for i, r in enumerate(refs)],
        },
    }


def test_updates_join_one_event_and_recap_counts_events(tmp_path: Path):
    log = WeatherEventLog(tmp_path / "events.db")
    assert log.record_alerts([_alert("a1")], NOW) == 1
    assert log.record_alerts([_alert("a1"), _alert("a2", refs=("a1",))], NOW) == 1   # a1 again is not new
    assert log.series_of("a2") == "a1"
    log.record_alerts([_alert("w1", event="Wind Advisory", same=("036061",), ugc=("NYZ072",))], NOW)
    log.record_alerts([_alert("c1", refs=("a1",), msg="Cancel")], NOW)                 # cancels are kept, not counted

    national = log.recap(2026)
    assert national["totalEvents"] == 2
    assert {e["event"]: e["count"] for e in national["byEvent"]} == {"Winter Weather Advisory": 1, "Wind Advisory": 1}
    washtenaw = log.recap(2026, fips="026161")
    assert washtenaw["totalEvents"] == 1 and washtenaw["byEvent"][0]["event"] == "Winter Weather Advisory"
    assert log.recap(2026, ugc="NYZ072")["totalEvents"] == 1
    assert log.recap(2025)["totalEvents"] == 0
    assert log.stats()["messages"] == 4 and log.stats()["events"] == 2


def test_snowfall_forecasts_are_kept_per_issue_and_ranked(tmp_path: Path):
    log = WeatherEventLog(tmp_path / "events.db")
    log.record_alerts([_alert("a1", geom={"type": "Polygon", "coordinates": [[[-84.0, 42.0], [-83.5, 42.0], [-83.5, 42.6], [-84.0, 42.0]]]})], NOW)
    assert not log.has_snowfall("a1", "2026121323")
    log.record_snowfall("a1", "2026121323", "a1", "s", "e", {"typicalLowIn": 3.2, "typicalHighIn": 4.8, "maxIn": 5.6}, NOW)
    log.record_snowfall("a1", "2026121400", "a1", "s", "e", {"typicalLowIn": 2.0, "typicalHighIn": 3.5, "maxIn": 4.4}, NOW)
    assert log.has_snowfall("a1", "2026121323")
    top = log.recap(2026)["biggestSnowForecasts"]
    assert len(top) == 1 and top[0]["maxIn"] == 5.6 and top[0]["typicalHighIn"] == 4.8


def _fake_run(root: Path, tag: str, mb: int) -> Path:
    d = root / tag
    d.mkdir(parents=True)
    (d / "meta.json").write_text("{}")
    np.zeros(mb * 1024 * 1024, np.uint8).tofile(d / "cum_det.npy")
    return d


def test_snowfall_storage_is_pruned_and_capped(tmp_path: Path, monkeypatch):
    svc = SnowfallService()
    svc._root_override = tmp_path
    for tag in ("2026121320", "2026121321", "2026121322", "2026121323"):
        _fake_run(tmp_path, tag, 2)
    (tmp_path / ".building_2026121400").mkdir()
    monkeypatch.setattr(settings, "snowfall_keep_runs", 2)
    monkeypatch.setattr(settings, "snowfall_max_disk_gb", 1.0)
    svc._prune_old_runs()
    assert [p.name for p in svc._stored_runs()] == ["2026121322", "2026121323"]
    assert not (tmp_path / ".building_2026121400").exists()

    # Disk cap: 3 MB allowed -> only the newest run survives
    monkeypatch.setattr(settings, "snowfall_max_disk_gb", 3 / 1024)
    svc._prune_old_runs()
    assert [p.name for p in svc._stored_runs()] == ["2026121323"]


def test_low_free_space_blocks_new_downloads(tmp_path: Path, monkeypatch):
    svc = SnowfallService()
    svc._root_override = tmp_path
    _fake_run(tmp_path, "2026121322", 1)
    _fake_run(tmp_path, "2026121323", 1)
    monkeypatch.setattr(settings, "snowfall_min_free_gb", 10.0)
    monkeypatch.setattr(svc, "_free_bytes", lambda: 5 * 1024**3)
    assert not svc._has_room()
    assert [p.name for p in svc._stored_runs()] == ["2026121323"]   # dropped to one run trying to make room
    monkeypatch.setattr(svc, "_free_bytes", lambda: 50 * 1024**3)
    assert svc._has_room()
