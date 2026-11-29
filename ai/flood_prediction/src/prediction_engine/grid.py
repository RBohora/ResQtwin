"""Canonical spatial reference grid for the ResQTwin GCC study area."""

from .contracts import RasterMetadata


GCC_REFERENCE_GRID = RasterMetadata(
    crs="EPSG:32644",
    width=2147,
    height=4233,
    transform=(10, 0, 406107.94, 0, -10, 1463231.56),
    resolution_x=10.0,
    resolution_y=10.0,
    nodata=-9999.0,
)

GRID_VERSION = "gcc_10m_v1"
