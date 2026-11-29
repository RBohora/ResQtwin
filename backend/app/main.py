
# Configure PROJ before importing any geospatial modules.
import os
import sys
from pathlib import Path
from importlib.util import find_spec


def configure_proj_environment():
    """Use the PROJ database compatible with this Rasterio installation."""

    candidates = []

    # Optional deployment override.
    configured_path = os.environ.get("RESQTWIN_PROJ_DATA")

    if configured_path:
        candidates.append(Path(configured_path))

    # Automatically locate the PROJ database bundled with Rasterio.
    rasterio_spec = find_spec("rasterio")

    if rasterio_spec and rasterio_spec.origin:
        rasterio_dir = Path(rasterio_spec.origin).resolve().parent
        candidates.append(rasterio_dir / "proj_data")

    # Support Conda and other environment layouts.
    prefix = Path(sys.prefix)
    candidates.extend([
        prefix / "Library" / "share" / "proj",
        prefix / "share" / "proj",
    ])

    proj_dir = next(
        (
            path.resolve()
            for path in candidates
            if (path / "proj.db").is_file()
        ),
        None,
    )

    if proj_dir is None:
        raise RuntimeError(
            "Compatible PROJ database not found. "
            "Check the Rasterio installation or RESQTWIN_PROJ_DATA."
        )

    # PROJ_DATA is the modern variable.
    # PROJ_LIB provides compatibility with older PROJ versions.
    os.environ["PROJ_DATA"] = str(proj_dir)
    os.environ["PROJ_LIB"] = str(proj_dir)

    print(f"[ResQTwin] PROJ database configured: {proj_dir}")


configure_proj_environment()


# Existing FastAPI and router imports continue below.


from fastapi import FastAPI

from app.routers.ai import router as ai_router
from app.routers.routing import router as routing_router
from app.routers.facilities import router as facilities_router
from app.routers.geospatial import router as geospatial_router
from app.routers.flood_intelligence import router as flood_intelligence_router


app = FastAPI(
    title="ResQTwin Backend",
    description="Backend and data services for the ResQTwin emergency response system",
    version="1.1.0",
)


@app.get("/")
def home():
    return {"message": "ResQTwin Backend is running!"}


app.include_router(ai_router)
app.include_router(routing_router)
app.include_router(facilities_router)
app.include_router(geospatial_router)
app.include_router(flood_intelligence_router)
