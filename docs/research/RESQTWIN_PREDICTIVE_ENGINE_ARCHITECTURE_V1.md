# ResQTwin Predictive Engine Architecture — V1

**Status:** Architecture proposal finalized; implementation pending  
**Study Area:** Greater Chennai Corporation (GCC), Chennai  
**Reference Grid:** EPSG:32644, 10 m  
**Forecast Horizons:** +1h, +3h, +6h  
**Prediction Type:** Experimental, non-probabilistic spatial flood-risk scenarios

---

## 1. Objective

Develop a standalone experimental spatial risk-scenario engine that uses eligible outputs from the existing ResQTwin AI components and validated spatial environmental inputs to generate horizon-specific risk layers.

The engine is not a physically validated hydrological or hydraulic flood-propagation model. It must not claim calibrated flood probabilities, flood depth, guaranteed inundation locations, or operational forecasting capability.

## 2. Existing Component Responsibilities

### 2.1 Model 1 — U-Net Satellite Flood Segmentation

**Input:** Sentinel-1 VV/VH imagery.

**Outputs:**
- Flood probability raster (model output; not assumed calibrated).
- Binary flood mask.
- Predictive entropy and confidence-related information.
- Acquisition and processing metadata where available.

**Role:** Provides satellite-derived inundation evidence and historical spatial context. Satellite evidence may only be used for a forecast issue time when its acquisition timestamp is known and is not later than that issue time.

The existing U-Net implementation and checkpoint must remain unchanged.

### 2.2 Model 2 — Environmental Rainfall Risk

**Inputs:** Recent rainfall and weather forecast observations.

**Outputs:**
- Environmental risk score.
- Environmental risk category.
- Availability, freshness and quality information.

**Role:** Provides supporting rainfall-related environmental evidence.

Model 2 is a heuristic assessment, not a trained or calibrated flood-prediction model. Its location-level score must never be copied across the GCC raster or interpreted as flood probability.

The existing implementation must remain unchanged.

### 2.3 New Experimental Prediction Engine

**Role:** Prepare eligible spatial features, evaluate input quality, apply documented horizon-specific scenario logic and generate experimental spatial risk outputs.

The engine must be independent of the existing U-Net, Model 2, Fusion 1.2 and backend implementation.

### 2.4 Fusion 1.2

**Role:** Preserve and report existing satellite and environmental assessments, including provenance, availability and uncertainty.

Fusion 1.2 does not generate a future flood forecast. Its existing implementation and contract must remain unchanged.

New prediction outputs will be packaged separately unless a future, explicitly approved integration contract is defined.

---

## 3. Input Contracts

### 3.1 Satellite Evidence

Expected information:
- Flood probability raster.
- Flood mask.
- Uncertainty or entropy raster.
- Acquisition timestamp.
- CRS, affine transform, dimensions and NoData information.
- Source and model version.

All spatial inputs must be checked for grid compatibility and validity.

### 3.2 Environmental Evidence

Expected information:
- Recent rainfall assessment.
- Forecast precipitation assessment.
- Environmental risk score and category.
- Source identifiers.
- Observation and forecast timestamps.
- Availability and quality warnings.

The location-level score is supporting evidence only. It is not a spatial rainfall raster.

### 3.3 Spatial Rainfall

A candidate spatial rainfall input is eligible only when the following are verified:
- Source identity.
- Measurement units.
- Accumulation interval or temporal meaning.
- Forecast issue timestamp.
- Valid timestamp or forecast period.
- Geographic coverage.
- Native spatial resolution.
- NoData and quality semantics.

Chennai DSS WFS layers remain conditional until these properties are verified. Layer names and numerical values alone do not establish forecast semantics.

IMERG Final Run is historical rainfall evidence, not a real-time forecast feed. RTDAS station observations remain supporting evidence until measurement and interval semantics are verified.

### 3.4 Geographic Context

Available:
- GCC boundary.
- GCC 10 m reference grid.
- Existing persistent-water information, subject to suitability checks.

Not verified in the inspected local inventory:
- Usable DEM/elevation dataset.
- Validated drainage, canal or river network dataset.
- Usable water-level time series.

Terrain- and drainage-dependent features must remain disabled until suitable datasets are acquired and validated.

---

## 4. Input Validation and Quality Gates

Before scenario generation, validate:
- CRS and grid alignment.
- Spatial coverage.
- Dimensions, transform and resolution.
- NoData and invalid values.
- Timestamp ordering and freshness.
- Rainfall units and temporal semantics.
- Source provenance and quality metadata.

Missing rainfall must never be interpreted as zero rainfall.

Coarse spatial inputs must retain their native support. Resampling to 10 m does not create genuine 10 m observations.

Satellite observations acquired after the forecast issue time must be excluded.

Insufficient or invalid inputs must result in an unavailable output or an explicitly documented reduced-evidence scenario, not fabricated values.

---

## 5. Experimental Prediction Workflow

1. Load input manifests and source metadata.
2. Validate temporal and spatial eligibility.
3. Validate raster grids and input quality.
4. Prepare eligible spatial features.
5. Evaluate evidence availability for each forecast horizon.
6. Apply documented, transparent, horizon-specific scenario logic.
7. Generate spatial risk scores and categories only where justified by available spatial evidence.
8. Generate uncertainty and data-quality indicators.
9. Write output rasters and metadata.
10. Record warnings, exclusions and provenance.

The +1h, +3h and +6h outputs must have independently documented temporal logic. They must not simply be copies of one another.

If valid horizon-specific inputs are unavailable, mark the corresponding horizon unavailable.

---

## 6. Output Contract

Each available forecast horizon should produce:

| Output | Description |
|---|---|
| `risk_score.tif` | Experimental relative risk score |
| `risk_category.tif` | Spatial risk category |
| `uncertainty.tif` | Explicit uncertainty indicator |
| `data_quality.tif` | Input quality and completeness indicator |
| `metadata.json` | Source, time, grid, configuration and limitation metadata |

The output package must record:
- Forecast horizon.
- Forecast issue timestamp.
- Input source timestamps.
- Native input resolutions.
- Model and configuration version.
- Risk-category thresholds.
- Missing-input and exclusion warnings.
- Uncertainty and provenance information.
- Explicit experimental/non-probabilistic designation.

No output may be described as a calibrated flood probability or flood depth.

---

## 7. Uncertainty and Limitations

The engine must distinguish:
- Uncertainty in source observations.
- Missing or stale input evidence.
- Spatial coverage limitations.
- Temporal alignment limitations.
- Model/scenario uncertainty.

A single confidence value must not conceal missing inputs or poor source quality.

The current available evidence does not establish sufficient support for a scientifically validated operational flood forecast for Chennai. The initial engine is therefore an experimental spatial risk-scenario system.

---

## 8. Integration Boundary

The AI/ML workstream is responsible for:
- Input preparation and validation.
- Standalone prediction engine.
- Scenario generation.
- Raster and metadata outputs.
- Testing and validation.
- Dependencies, sample inputs and outputs.
- Integration documentation and handoff.

Raghav's backend workstream is responsible for:
- FastAPI integration.
- Flood Analysis frontend integration.
- Emergency Response map integration.
- AI flood-aware routing integration.
- End-to-end platform testing.

The existing U-Net, Model 2, Fusion 1.2 and routing implementation must not be modified as part of standalone engine development without explicit approval.

---

## 9. Implementation Gate

Implementation may begin after the input feasibility decisions and architecture are documented.

The first implementation must prioritize:
1. Independent module structure.
2. Explicit input contracts and validation.
3. Honest unavailable-state handling.
4. Reproducible scenario logic.
5. Output metadata and provenance.
6. Tests for invalid, missing, stale and incompatible inputs.

No model performance or forecast accuracy claim may be made without appropriate independent validation.
