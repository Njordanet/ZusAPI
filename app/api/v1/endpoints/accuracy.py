from typing import Any, Dict
from fastapi import APIRouter, Depends, Query
from app.api.v1.endpoints.accounts import verify_admin_key
from app.services.db import db_manager

router = APIRouter()


@router.get(
    "/accuracy/report",
    dependencies=[Depends(verify_admin_key)],
    summary="Get verification accuracy leaderboard, microclimate regime breakdown & radar nowcast metrics",
)
async def get_accuracy_report(
    days: int = Query(14, ge=1, le=90, description="Trailing verification window in days"),
) -> Dict[str, Any]:
    return await db_manager.get_accuracy_report(days=days)
