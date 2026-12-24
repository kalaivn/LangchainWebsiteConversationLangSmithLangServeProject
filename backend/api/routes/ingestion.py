"""Website-ingestion HTTP endpoint."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, HttpUrl

from backend.container import container
from backend.ingestion.website_ingestion_service import InvalidWebsiteURL

router = APIRouter(prefix="/api", tags=["website ingestion"])


class IngestWebsiteRequest(BaseModel):
    """Validated request body for website indexing."""
    url: HttpUrl


@router.post("/ingest")
def ingest_website(request: IngestWebsiteRequest) -> dict:
    """Delegate ingestion work to the ingestion service, not the API layer."""
    try:
        return container.ingestion_service.ingest(str(request.url))
    except InvalidWebsiteURL as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # Keep the response readable; detailed traceback remains in backend logs.
        raise HTTPException(
            status_code=500,
            detail=f"Website ingestion failed: {exc}",
        ) from exc
