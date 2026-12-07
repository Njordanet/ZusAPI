import pytest
from unittest.mock import patch
from fastapi import HTTPException

from app.services.account_service import _get_supabase_headers


def test_get_supabase_headers_legacy_jwt():
    with patch("app.services.account_service.settings") as mock_settings:
        mock_settings.supabase_url = "https://example.supabase.co"
        mock_settings.supabase_service_role_key = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.dummy.sig"
        headers = _get_supabase_headers()
        assert headers["apikey"] == "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.dummy.sig"
        assert headers["Authorization"] == "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.dummy.sig"
        assert headers["Content-Type"] == "application/json"
        assert headers["Prefer"] == "return=representation"


def test_get_supabase_headers_sb_secret():
    with patch("app.services.account_service.settings") as mock_settings:
        mock_settings.supabase_url = "https://example.supabase.co"
        mock_settings.supabase_service_role_key = "sb_secret_abc123xyz"
        headers = _get_supabase_headers()
        assert headers["apikey"] == "sb_secret_abc123xyz"
        assert "Authorization" not in headers
        assert headers["Content-Type"] == "application/json"
        assert headers["Prefer"] == "return=representation"


def test_get_supabase_headers_missing_config():
    with patch("app.services.account_service.settings") as mock_settings:
        mock_settings.supabase_url = None
        mock_settings.supabase_service_role_key = None
        with pytest.raises(HTTPException) as exc_info:
            _get_supabase_headers()
        assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_redeem_founder_code_rpc_invalid_code():
    from unittest.mock import AsyncMock, MagicMock
    from app.services.account_service import account_service, _REDEMPTION_FAILED_ATTEMPTS

    _REDEMPTION_FAILED_ATTEMPTS.clear()
    mock_res = MagicMock()
    mock_res.status_code = 200
    mock_res.json.return_value = [{"ok": False, "error_code": "invalid_code"}]

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_res

    with patch("app.services.account_service.http_pool.get_client", return_value=mock_client), \
         patch("app.services.account_service.settings") as mock_settings:
        mock_settings.supabase_url = "https://example.supabase.co"
        mock_settings.supabase_service_role_key = "sb_secret_test"
        with pytest.raises(HTTPException) as exc_info:
            await account_service.redeem_founder_code("user-invalid", "ZUS-FOUNDER-AAAA-BBBB", "ip-invalid")
        assert exc_info.value.status_code == 400
        assert exc_info.value.detail == "Invalid founder code."


@pytest.mark.asyncio
async def test_redeem_founder_code_rpc_already_redeemed():
    from unittest.mock import AsyncMock, MagicMock
    from app.services.account_service import account_service, _REDEMPTION_FAILED_ATTEMPTS

    _REDEMPTION_FAILED_ATTEMPTS.clear()
    mock_res = MagicMock()
    mock_res.status_code = 200
    mock_res.json.return_value = [{"ok": False, "error_code": "already_redeemed"}]

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_res

    with patch("app.services.account_service.http_pool.get_client", return_value=mock_client), \
         patch("app.services.account_service.settings") as mock_settings:
        mock_settings.supabase_url = "https://example.supabase.co"
        mock_settings.supabase_service_role_key = "sb_secret_test"
        with pytest.raises(HTTPException) as exc_info:
            await account_service.redeem_founder_code("user-already", "ZUS-FOUNDER-AAAA-BBBB", "ip-already")
        assert exc_info.value.status_code == 409
        assert "already redeemed" in exc_info.value.detail


@pytest.mark.asyncio
async def test_redeem_founder_code_rpc_success():
    from unittest.mock import AsyncMock, MagicMock
    from app.services.account_service import account_service, _REDEMPTION_FAILED_ATTEMPTS
    from app.models.accounts import EntitlementResponse

    _REDEMPTION_FAILED_ATTEMPTS.clear()
    mock_res = MagicMock()
    mock_res.status_code = 200
    mock_res.json.return_value = [
        {"ok": True, "error_code": None, "tier": "founder", "status": "active", "source": "founder_code"}
    ]

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_res

    expected_entitlement = EntitlementResponse(
        user_id="user-success",
        tier="founder",
        status="active",
        source="founder_code",
        is_founder=True,
    )

    with patch("app.services.account_service.http_pool.get_client", return_value=mock_client), \
         patch("app.services.account_service.settings") as mock_settings, \
         patch.object(account_service, "get_entitlement", new_callable=AsyncMock) as mock_get_ent:
        mock_settings.supabase_url = "https://example.supabase.co"
        mock_settings.supabase_service_role_key = "sb_secret_test"
        mock_get_ent.return_value = expected_entitlement

        result = await account_service.redeem_founder_code("user-success", "ZUS-FOUNDER-AAAA-BBBB", "ip-success")
        assert isinstance(result, EntitlementResponse)
        assert result.tier == "founder"
        assert result.status == "active"
        mock_get_ent.assert_awaited_once_with("user-success")


def test_account_service_source_contract_assertions():
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "app" / "services" / "account_service.py"
    content = path.read_text(encoding="utf-8")
    for pattern in ["user_profiles?id=", "times_redeemed", "\"code_redemption\"", "\"google_play\""]:
        assert content.count(pattern) == 0, f"Found forbidden pattern '{pattern}' in account_service.py"


@pytest.mark.asyncio
async def test_verify_apple_purchase_trialing_status():
    from unittest.mock import AsyncMock, MagicMock
    from app.services.account_service import account_service
    from app.models.accounts import AppleVerifyRequest, EntitlementResponse

    mock_client = AsyncMock()
    patch_res = MagicMock()
    patch_res.status_code = 200
    mock_client.patch.return_value = patch_res

    current_free = EntitlementResponse(user_id="u-trial", tier="free", status="active")
    expected_trial = EntitlementResponse(
        user_id="u-trial",
        tier="pro",
        status="trialing",
        product_id="com.zuscast.mobile.pro.annual",
        source="app_store",
        is_pro=True,
        auto_renew=True,
    )

    tx_payload = {
        "originalTransactionId": "1000000999",
        "productId": "com.zuscast.mobile.pro.annual",
        "expiresDate": 1893456000000,
        "offerType": 1,
    }

    with patch("app.services.account_service.http_pool.get_client", return_value=mock_client), \
         patch("app.services.account_service.settings") as mock_settings, \
         patch.object(account_service, "_verify_apple_jws", return_value=tx_payload), \
         patch.object(account_service, "get_entitlement", new_callable=AsyncMock, side_effect=[current_free, expected_trial]):
        mock_settings.supabase_url = "https://example.supabase.co"
        mock_settings.supabase_service_role_key = "sb_secret_test"

        res = await account_service.verify_apple_purchase(
            "u-trial",
            AppleVerifyRequest(signed_transaction_info="dummy.jws.sig"),
        )
        assert res.status == "trialing"
        assert res.is_pro is True
        patch_json = mock_client.patch.call_args.kwargs["json"]
        assert patch_json["status"] == "trialing"


@pytest.mark.asyncio
async def test_delete_account_revokes_apple_and_propagates_failure():
    from unittest.mock import AsyncMock, MagicMock
    from app.services.account_service import account_service

    mock_client = AsyncMock()
    ok_res = MagicMock(status_code=200)
    ok_res.json.return_value = {"refresh_token": "rt_123"}
    mock_client.post.return_value = ok_res
    mock_client.delete.return_value = MagicMock(status_code=204)

    with patch("app.services.account_service.http_pool.get_client", return_value=mock_client), \
         patch("app.services.account_service.settings") as mock_settings, \
         patch.object(account_service, "_build_apple_signin_client_secret", return_value="jwt_secret"):
        mock_settings.supabase_url = "https://example.supabase.co"
        mock_settings.supabase_service_role_key = "sb_secret_test"
        mock_settings.apple_bundle_id = "com.zuscast.mobile"

        result = await account_service.delete_account("u-del", apple_authorization_code="code_xyz")
        assert result == {"deleted": True, "user_id": "u-del", "apple_revoked": True}
        assert mock_client.post.await_count == 2
        assert mock_client.delete.await_count == 4

    # Failure propagation when Supabase auth delete returns 500
    fail_client = AsyncMock()
    fail_client.delete.return_value = MagicMock(status_code=500, text="internal error")
    with patch("app.services.account_service.http_pool.get_client", return_value=fail_client), \
         patch("app.services.account_service.settings") as mock_settings:
        mock_settings.supabase_url = "https://example.supabase.co"
        mock_settings.supabase_service_role_key = "sb_secret_test"
        with pytest.raises(HTTPException) as exc_info:
            await account_service.delete_account("u-fail")
        assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_redeem_founder_code_preserves_existing_founder_or_lifetime():
    from unittest.mock import AsyncMock, MagicMock
    from app.services.account_service import account_service, _REDEMPTION_FAILED_ATTEMPTS
    from app.models.accounts import EntitlementResponse

    for existing_tier in ("founder", "lifetime"):
        _REDEMPTION_FAILED_ATTEMPTS.clear()
        get_res = MagicMock()
        get_res.status_code = 200
        get_res.json.return_value = [{"tier": existing_tier, "status": "active"}]

        mock_client = AsyncMock()
        mock_client.get.return_value = get_res

        expected = EntitlementResponse(
            user_id=f"u-{existing_tier}",
            tier=existing_tier,
            status="active",
            is_pro=True,
            is_lifetime=True,
            is_founder=(existing_tier == "founder"),
        )

        with patch("app.services.account_service.http_pool.get_client", return_value=mock_client), \
             patch("app.services.account_service.settings") as mock_settings, \
             patch.object(account_service, "get_entitlement", new_callable=AsyncMock, return_value=expected):
            mock_settings.supabase_url = "https://example.supabase.co"
            mock_settings.supabase_service_role_key = "sb_secret_test"

            res = await account_service.redeem_founder_code(
                f"u-{existing_tier}",
                "ZUS-FOUNDER-AAAA-BBBB",
                "ip-preserve",
            )
            assert res.tier == existing_tier
            assert res.is_pro is True
            assert mock_client.post.await_count == 0


@pytest.mark.asyncio
async def test_apple_webhook_preserves_lifetime_tier():
    from unittest.mock import AsyncMock, MagicMock
    from app.services.account_service import account_service

    outer_payload = {
        "notificationType": "EXPIRED",
        "data": {"signedTransactionInfo": "dummy.tx.jws"},
    }
    tx_payload = {"originalTransactionId": "tx-life-1", "expiresDate": 1700000000000}

    get_res = MagicMock()
    get_res.status_code = 200
    get_res.json.return_value = [{"user_id": "u-life", "tier": "lifetime", "status": "active"}]

    mock_client = AsyncMock()
    mock_client.get.return_value = get_res

    with patch("app.services.account_service.http_pool.get_client", return_value=mock_client), \
         patch("app.services.account_service.settings") as mock_settings, \
         patch.object(account_service, "_verify_apple_jws", side_effect=[outer_payload, tx_payload]):
        mock_settings.supabase_url = "https://example.supabase.co"
        mock_settings.supabase_service_role_key = "sb_secret_test"

        res = await account_service.handle_apple_webhook("dummy.outer.jws")
        assert res["status"] == "processed"
        assert mock_client.patch.await_count == 0


@pytest.mark.asyncio
async def test_google_rtdn_preserves_lifetime_tier():
    import base64
    import json
    from unittest.mock import AsyncMock, MagicMock
    from app.services.account_service import account_service

    encoded = base64.b64encode(
        json.dumps({"subscriptionNotification": {"purchaseToken": "tok-1", "notificationType": 7}}).encode("utf-8")
    ).decode("utf-8")

    get_res = MagicMock()
    get_res.status_code = 200
    get_res.json.return_value = [{"user_id": "u-glife", "tier": "lifetime", "status": "active"}]

    mock_client = AsyncMock()
    mock_client.get.return_value = get_res

    with patch("app.services.account_service.http_pool.get_client", return_value=mock_client), \
         patch("app.services.account_service.settings") as mock_settings:
        mock_settings.supabase_url = "https://example.supabase.co"
        mock_settings.supabase_service_role_key = "sb_secret_test"

        res = await account_service.handle_google_rtdn({"message": {"data": encoded}})
        assert res["status"] == "processed"
        assert mock_client.patch.await_count == 0

