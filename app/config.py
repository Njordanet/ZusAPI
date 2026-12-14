from pydantic_settings import BaseSettings
from typing import Optional
from pathlib import Path

def _get_version() -> str:
    version_file = Path(__file__).resolve().parent.parent / "VERSION"
    if version_file.exists():
        return version_file.read_text(encoding="utf-8").strip().lstrip("v")
    return "1.3.0"

class Settings(BaseSettings):
    app_name: str = "ZüsAPI"
    app_version: str = _get_version()
    app_env: str = "production"
    debug: bool = False
    
    host: str = "0.0.0.0"
    port: int = 8000
    
    # Storage / Data directory for datasets & cache
    data_dir: Path = Path("/app/data")
    
    # PostgreSQL + PostGIS connection URL
    database_url: str = "postgresql://zus:zus_olympus_pass@zus-db:5432/zus_telemetry"
    
    # Upstream Multi-Model Meteorological Providers
    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    open_meteo_air_quality_url: str = "https://air-quality-api.open-meteo.com/v1/air-quality"
    open_meteo_geocoding_url: str = "https://geocoding-api.open-meteo.com/v1/search"
    open_meteo_api_key: str = ""
    
    # NWS (National Weather Service) & NOAA Aviation Weather Center (METAR + CWOP)
    nws_base_url: str = "https://api.weather.gov"
    noaa_metar_url: str = "https://aviationweather.gov/api/data/metar"
    
    # Optional Nowcasting API Keys
    pirate_weather_api_key: str = ""
    tomorrow_io_api_key: str = ""

    # Accounts & Authentication (Supabase)
    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_service_role_key: str = ""
    supabase_jwt_secret: str = ""
    zus_admin_api_key: str = ""
    founder_auto_cutoff_iso: str = ""

    # StoreKit 2 & App Store Server Notifications
    apple_bundle_id: str = "com.zuscast.mobile"
    apple_issuer_id: str = ""
    apple_key_id: str = ""
    apple_private_key_pem: str = ""

    # Sign in with Apple Token Revocation (App Store 5.1.1(v))
    apple_signin_team_id: str = ""
    apple_signin_key_id: str = ""
    apple_signin_private_key_pem: str = ""

    # Google Play Billing & Real-Time Developer Notifications
    google_play_package_name: str = "com.zuscast.mobile"
    google_service_account_json: str = ""
    google_rtdn_webhook_token: str = ""
    
    # Cache & Verification Loop Settings
    cache_ttl_seconds: int = 600  # 10 minutes for neighborhood/city cache sharing
    nwp_base_ttl_seconds: int = 1800  # 30 minutes for upstream multi-model NWP base payload
    aqi_cache_ttl_seconds: int = 1800  # 30 minutes for AQI/timezone cache
    verification_interval_seconds: int = 7200  # 2 hours background verification pass
    standard_lapse_rate_c_per_km: float = 6.5  # Standard adiabatic lapse rate (-6.5°C / 1000m)
    zus_accuracy_v2: bool = True  # Runtime kill-switch for accuracy v2 algorithms
    zus_accuracy_v3: bool = True
    glm_enabled: bool = True
    satellite_cloud_enabled: bool = True
    mrms_dualpol_enabled: bool = True
    radar_hrrr_surface_gate: bool = True      # Kill-switch: gate future HRRR radar by surface PRATE to remove virga
    radar_precip_phase_colors: bool = True    # Kill-switch: 8-bit indexed Rain/Mix/Snow radar palette vs classic intensity
    benchmark_panel_enabled: bool = True
    snowfall_enabled: bool = True  # Regional snowfall forecast maps for winter alerts
    snowfall_max_hours: int = 72
    snowfall_refresh_minutes: int = 20
    snowfall_keep_runs: int = 2            # current run + the one before (clients may still hold its tile URLs)
    snowfall_max_disk_gb: float = 6.0      # hard cap for all stored snowfall runs
    snowfall_min_free_gb: float = 15.0     # never start a download below this much free disk
    event_log_enabled: bool = True         # permanent log of weather alerts for the year-end recap
    event_log_minutes: int = 10
    nwp_cache_grid_deg: float = 0.08
    station_max_age_minutes: int = 65  # Reject stale surface station observations older than 65m

    # APNs Live Activity Push
    apns_key_path: str = ""
    apns_key_id: str = ""
    apns_team_id: str = ""
    apns_bundle_id: str = "com.zuscast.mobile"
    apns_use_sandbox: bool = False
    live_activity_enabled: bool = True
    live_activity_refresh_minutes: int = 15
    live_activity_chain_after_seconds: int = 27000  # 7h 30m
    live_activity_test_seconds: int = 0             # dev flag LIVE_ACTIVITY_TEST_SECONDS
    
    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
