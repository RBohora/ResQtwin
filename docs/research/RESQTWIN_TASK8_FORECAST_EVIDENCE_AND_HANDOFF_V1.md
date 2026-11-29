# ResQTwin ? Task 8 Forecast Evidence and Integration Handoff

**Version:** 1.0  
**Study area:** Greater Chennai Corporation, Chennai  
**Forecast horizons:** +1h, +3h, +6h  
**Status:** Forecast evidence package generated; spatial flood-risk prediction remains unavailable.

## 1. Purpose

This package records available forecast evidence for three future horizons and adds separately identified historical geographic context from JRC Global Surface Water.

It does not claim calibrated flood prediction, flood probability, water depth, or future inundation boundaries.

## 2. Forecast evidence

**Provider:** Open-Meteo  
**Retrieved at:** 2026-11-19T05:19:21.617377+05:30  
**Distinct forecast model grid cells:** 9  
**Forecast horizons:** +1h, +3h, +6h

The nine distinct model grid cells were sampled for each horizon. All nine returned 0.0 mm precipitation and 0% precipitation probability at the selected valid forecast times.

The selected valid times are recorded in:
`data/processed/chennai/open_meteo_forecast_audit_v1.json`

The forecast points are sparse evidence, not a continuous GCC-wide rainfall surface. Their placement on the GCC reference grid does not make the forecast a native 10 m product.

## 3. JRC geographic context

Source: JRC Global Surface Water occurrence and permanent-water products.

Assessment:
`data/processed/chennai/persistent_water/jrc_geographic_context_assessment_v1.json`

Processed occurrence raster:
`data/processed/chennai/persistent_water/jrc_occurrence_gcc_utm44n.tif`

Processed permanent-water raster:
`data/processed/chennai/persistent_water/jrc_permanent_water_80_gcc_utm44n.tif`

Both rasters align with the GCC reference grid:
- CRS: EPSG:32644
- Dimensions: 2147 x 4233
- Pixel resolution: 10 m

Occurrence raster has 3,210,188 valid pixels. Permanent-water raster has 2,288,551 valid pixels.

Important: these are historical surface-water context layers. They do not establish future flood susceptibility. The processed occurrence raster uses 0 as NoData, so excluded pixels must not be interpreted as confirmed dry areas.

At the nine forecast points, JRC occurrence was available at 3 points and permanent-water context at 2 points for each horizon.

## 4. Enriched forecast evidence

Directory:
`data/processed/chennai/forecast_context_evidence_v1/`

Files:
- `open_meteo_1h_context_evidence.geojson`
- `open_meteo_3h_context_evidence.geojson`
- `open_meteo_6h_context_evidence.geojson`
- `forecast_context_evidence_manifest_v1.json`

Each GeoJSON retains the forecast point and its source properties, with separate JRC occurrence and permanent-water fields. Missing context is represented as unavailable/null.

JRC context is not mathematically fused with rainfall and is not used to manufacture a flood-risk score.

## 5. Existing forecast raster evidence

Directory:
`data/processed/chennai/open_meteo_spatial_layers_v1/`

The existing per-horizon GeoTIFF package contains precipitation, precipitation probability, risk-score, risk-category, uncertainty and data-quality files.

These are sparse point samples encoded on the GCC reference grid. Only nine sample pixels are valid in the point-evidence layers. They are not continuous 10 m forecasts.

The risk-score masks have been corrected to zero valid pixels for all three horizons. The risk assessment is unavailable. Category code 0 denotes unavailable, not low risk.

## 6. Interpretation and limitations

- All sampled forecast rainfall values and precipitation probabilities are zero for all three horizons.
- Only nine distinct forecast model grid cells are represented.
- No verified usable DEM or drainage network is currently available in the inspected project inventory.
- JRC describes historical surface-water occurrence, not future flood susceptibility.
- Existing 2021 Sentinel-1 scenes are historical evidence and must not be presented as current flood conditions.
- No calibrated Chennai multi-horizon flood model or suitable labels are available to substantiate calibrated probabilities or performance claims.
- No exact inundation boundary or flood depth is produced.

Consequently, Task 8's evidence acquisition and export work is delivered, but the requirement for defensible spatial flood-risk prediction layers is not fulfilled with the current inputs.

## 7. Integration guidance for Raghav

The backend may consume the enriched GeoJSON evidence as optional forecast-context evidence.

Recommended presentation:
- Show +1h, +3h and +6h forecast evidence as separate selectable horizons.
- Display precipitation and precipitation probability with provider and valid-time provenance.
- Display JRC occurrence/permanent-water context as separate historical geographic layers.
- Clearly show missing spatial coverage and unavailable risk assessment.
- Do not display unavailable risk values as zero or low risk.
- Do not use these outputs as calibrated flood probabilities, water depths, or validated road-flood exposure.
- Do not modify Fusion 1.2; this evidence package is independent.

Raghav remains responsible for FastAPI integration, Flood Analysis and Emergency Response map integration, routing integration, and end-to-end testing.

## 8. Ownership and status

AI/ML evidence preparation and export: Intekhab  
Backend, frontend, map and routing integration: Raghav

**Task 8 status:** Partially delivered. Forecast evidence, JRC context assessment and integration handoff are prepared. Genuine spatial flood-risk prediction remains blocked by insufficient spatial forecast coverage and missing validated susceptibility inputs.

## 9. Predictive engine execution and export verification

**Verification date:** 2026-11-19

The standalone prediction engine was exercised with synthetic native-grid rainfall inputs for +1h, +3h and +6h.

Results:
- All three horizons executed successfully with `CONDITIONAL` status.
- Each horizon generated risk-score, risk-category, uncertainty, data-quality and metadata outputs.
- All five outputs were present and readable for every horizon.
- Raster dimensions, CRS and affine transforms were aligned across the outputs.
- GeoJSON export succeeded for all three horizons, with valid FeatureCollection structure and EPSG:32644 CRS.
- Each synthetic 2x2 test raster contained four valid pixels.
- Full existing AI regression suite: 57/57 tests passed.

**Important distinction:** These checks verify engine execution, output integrity and export behaviour using synthetic inputs. They do not validate real Chennai forecast accuracy or establish that the current Open-Meteo point samples can support continuous spatial risk layers.

The real forecast evidence remains unchanged: nine sampled grid cells per horizon, zero reported precipitation and precipitation probability, and spatial risk assessment unavailable. The point-sample rejection safeguard remains active.

**Verification status:** Synthetic engine execution and export checks passed. Real spatial forecast eligibility remains unavailable with the current evidence.
