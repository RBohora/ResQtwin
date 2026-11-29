# ResQTwin — Final AI/ML Handoff (Experimental Spatial Scenario Pipeline)

**Handoff date:** 19 November 2026  
**Study area:** Greater Chennai Corporation  
**Status:** Conditional experimental pipeline; not operational flood forecasting.

## 1. Deliverable

The standalone prediction engine supports separate +1h, +3h and +6h scenario runs. This bundle adds explicit `interpolated_grid` support and a runner that reads the three separate Open-Meteo forecast GeoJSON files, interpolates their nine point samples within the convex hull of the points, runs the existing rainfall-risk scorer, and exports GeoTIFF and GeoJSON outputs.

## 2. Input evidence

Source directory:
`data/processed/chennai/open_meteo_forecast_evidence_v1/`

- `open_meteo_1h_evidence.geojson`
- `open_meteo_3h_evidence.geojson`
- `open_meteo_6h_evidence.geojson`
- `forecast_evidence_manifest.json`

The manifest records retrieval at `2026-11-19T05:19:21.617377+05:30`. Each horizon file contains nine point samples. All 27 `precipitation_mm` values are 0.0 and all precipitation probabilities are 0. Precipitation probability is not flood probability.

The valid times are 07:00, 09:00 and 12:00. Relative to the manifest retrieval time, these are approximately 1.68, 3.68 and 6.68 hours, not exact +1h/+3h/+6h leads. The engine records actual lead times and warns about the mismatch. This snapshot is historical and must not be presented as a live forecast.

## 3. Spatial processing

- Source points are transformed from EPSG:4326 to EPSG:32644.
- IDW interpolation uses power 2 and up to four nearest points.
- Valid output support is restricted to the convex hull of the nine sample points; outside it is nodata.
- Output raster dimensions and transform match the existing GCC reference grid (2147 × 4233, EPSG:32644, 10 m output pixels).
- **The 10 m output pixel size is a storage/alignment grid, not native weather resolution.** Nine point samples do not establish a 10 m meteorological surface.
- Since all samples are zero, the interpolated rainfall values remain zero; interpolation does not manufacture spatial variation.

## 4. Risk calculation and interpretation

The existing rainfall-only experimental index is:
`min(rainfall_mm_hr / 50.0 * 100, 100)`

Provisional classes:
- Low: 0 to <25
- Moderate: 25 to <50
- High: 50 to <75
- Very high: 75 to 100

For this source snapshot, the rainfall-driven index is zero throughout supported pixels. This is a **NO_RAINFALL_SIGNAL** result, not evidence that flood risk is zero. The uncertainty layer remains an evidence-limitation index, not a probability. The existing default reflects missing terrain, drainage and local training validation.

## 5. Expected outputs

After running the command below, outputs are written under:
`data/processed/chennai/spatial_prediction_scenarios_v1/`

For each horizon:
- `gcc_flood_risk_{horizon}_risk_score.tif`
- `gcc_flood_risk_{horizon}_risk_category.tif`
- `gcc_flood_risk_{horizon}_uncertainty.tif`
- `gcc_flood_risk_{horizon}_data_quality.tif`
- `gcc_flood_risk_{horizon}_metadata.json`
- `gcc_flood_risk_{horizon}_risk_category.geojson`

A run-level `spatial_prediction_run_summary.json` is also generated.

## 6. Execution

Copy the files in this bundle into the repository, preserving their relative paths. From the repository root, activate the existing virtual environment and run:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python ai/flood_prediction/run_spatial_predictions.py
```

Dependencies used by the runner: `numpy`, `rasterio`, `pyproj`, `scipy`, `shapely`. The project environment should already contain rasterio and shapely; install missing dependencies only if the import reports one missing.

## 7. Explicitly not completed

- No DEM/elevation conditioning.
- No drainage network, culvert, river or waterbody proximity/flow modelling.
- No soil infiltration, imperviousness, land-use or hydraulic routing.
- No calibrated flood probability, water depth, inundation extent or validated forecast accuracy.
- No native gridded weather forecast or native forecast cell boundaries.
- No verified pixel-to-grid-cell satellite fusion.
- No change to Model 1 U-Net or Fusion 1.2.
- No backend, Flood Analysis page, Emergency Response map or AI-aware routing integration in this handoff.

## 8. Integration boundary for Raghav

Treat each horizon folder as a separate conditional scenario. Preserve source valid time, actual lead time, source point count, interpolation method, support mask, uncertainty and warnings in the API response. Do not merge the rainfall index with Model 1 satellite probability or label it flood probability. Model 1 remains historical satellite evidence; Fusion 1.2 remains separate.

## 9. Handoff acceptance

The handoff is complete only after the runner executes successfully and the three horizon directories contain their expected raster, metadata and GeoJSON files. A successful run proves pipeline execution and file generation, **not flood prediction accuracy**.
