"""Health-check route."""
from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/api/health")
def health_check() -> dict:
    """Return a small response so the frontend can check backend availability."""
    return {"status": "ok", "service": "modular-website-rag"}
