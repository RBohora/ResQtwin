import { useState, useEffect } from "react";
import "./App.css";
import * as L from "leaflet";
import { divIcon } from "leaflet";
import "leaflet.markercluster";
import FloodAnalysis from "./components/FloodAnalysis";
import "leaflet.markercluster/dist/MarkerCluster.css";
import "leaflet.markercluster/dist/MarkerCluster.Default.css";
import { useMap, useMapEvents } from "react-leaflet";


import {
  FloodEvidenceOverlay,
  useFloodEvidence
} from "./components/FloodEvidence";

import {
  MapContainer,
  TileLayer,
  Marker,
  Popup,
  Tooltip,
  Circle,
  CircleMarker,
  Polygon,
  Polyline,
  GeoJSON,
  ImageOverlay,
} from "react-leaflet";
import "leaflet/dist/leaflet.css";

function bindHotspotPopup(feature, layer) {
  const properties = feature?.properties || {};
  const floodPixels = Number(properties.flood_pixel_count || 0).toLocaleString("en-IN");
  const areaKm2 = Number(properties.zone_area_km2 || 0).toFixed(3);
  const meanProbability = Number(properties.mean_probability_of_flood_pixels || 0).toFixed(3);
  const lines = [
    "<strong>Satellite flood zone</strong>",
    `Indication pixels: ${floodPixels}`,
    `Mapped area: ${areaKm2} km²`,
    `Average flood probability: ${meanProbability}`,
  ];
  layer.bindPopup(lines.join("<br/>"));
}

const layerData = {
  "Flood & Water": [
    "Rainfall Outlook Zones",
    "Rainfall Intensity",
    "Rainfall Uncertainty",
    "Forecast Coverage",
    "Satellite Flood Probability",
    "Flood Classification Mask",
    "Model Uncertainty",
    "Confidence Indicator",
    "Satellite Flood Zones",
    "Lakes / Water Bodies",
  ],

  Routing: [
    "Evacuation Routes",
  ],

  "Emergency Infrastructure": [
    "Hospitals",
    "Shelters",
    "Emergency Vehicles",
  ],

};

// Only layers with an existing map implementation are enabled.
// Demo/sample data is explicitly identified.
const layerConfigByName = {
  "Rainfall Outlook Zones": { key: "spatialScenario", status: "RAINFALL OUTLOOK", description: "Forecast-based rainfall outlook zones" },
  "Rainfall Intensity": { key: "spatialScenarioScore", status: "RAINFALL OUTLOOK", description: "Forecast rainfall amount weighted by its chance of rain" },
  "Rainfall Uncertainty": { key: "spatialScenarioUncertainty", status: "UNCERTAINTY", description: "Confidence context for the rainfall outlook" },
  "Forecast Coverage": { key: "spatialScenarioQuality", status: "DATA COVERAGE", description: "Coverage of forecast inputs across the map" },
  "Satellite Flood Probability": { key: "unetProbability", status: "SATELLITE MODEL", description: "Flood probability layer from the latest satellite analysis" },
  "Flood Classification Mask": { key: "unetMask", status: "SATELLITE MODEL", description: "Flood classification layer from the latest satellite analysis" },
  "Model Uncertainty": { key: "unetEntropy", status: "MODEL CONTEXT", description: "Model uncertainty across the satellite analysis" },
  "Confidence Indicator": { key: "unetConfidence", status: "MODEL CONTEXT", description: "Relative confidence across the satellite analysis" },
  "Satellite Flood Zones": {
    key: "floodRisk",
    status: "MODEL OUTPUT",
    description: "Grouped flood indication zones from the latest satellite analysis",
  },

  "Lakes / Water Bodies": {
    key: "waterBodies",
    status: "DEMO",
    description: "Illustrative water-body markers",
  },

  "Evacuation Routes": {
    key: "evacuationRoutes",
    status: "ROUTE OUTPUT",
    description: "OSM baseline and flood-aware routes calculated from selected map points",
  },

  "Hospitals": {
    key: "hospitals",
    status: "DATA LOADED",
    description: "Facility GeoJSON",
  },

  "Shelters": {
    key: "shelters",
    status: "DATA LOADED",
    description: "Relief-centre GeoJSON",
  },

  "Emergency Vehicles": {
    key: "emergencyVehicles",
    status: "DEMO",
    description: "Sample response vehicle",
  },
};


const layerKeyByName = {
  "Rainfall Outlook Zones": "spatialScenario",
  "Rainfall Intensity": "spatialScenarioScore",
  "Rainfall Uncertainty": "spatialScenarioUncertainty",
  "Forecast Coverage": "spatialScenarioQuality",
  "Satellite Flood Probability": "unetProbability",
  "Flood Classification Mask": "unetMask",
  "Model Uncertainty": "unetEntropy",
  "Confidence Indicator": "unetConfidence",
  "Satellite Flood Zones": "floodRisk",
  "Lakes / Water Bodies": "waterBodies",
  "Evacuation Routes": "evacuationRoutes",
  "Hospitals": "hospitals",
  "Shelters": "shelters",
  "Emergency Vehicles": "emergencyVehicles",
};

const routes = [
  {
    id: "R01",
    name: "Route A",
    distance: "5.2 km",
    eta: "14 min",
    risk: "HIGH",
    safety: 64,
    confidence: 61,
  },
  {
    id: "R02",
    name: "Route B",
    distance: "7.1 km",
    eta: "18 min",
    risk: "LOW",
    safety: 91,
    confidence: 84,
    recommended: true,
  },
  {
    id: "R03",
    name: "Route C",
    distance: "6.4 km",
    eta: "17 min",
    risk: "MODERATE",
    safety: 78,
    confidence: 76,
  },
];


const chennaiFeatures = {
  hospitals: [
    {
      name: "City Hospital",
      position: [13.0604, 80.2496],
    },
    {
      name: "Chennai Government Hospital",
      position: [13.0827, 80.2785],
    },
  ],

  shelters: [
    {
      name: "Shelter #04",
      position: [12.9784, 80.2214],
    },
    {
      name: "Emergency Shelter #02",
      position: [13.0338, 80.2207],
    },
  ],

  vehicles: [
    {
      name: "Rescue Vehicle R21",
      position: [12.9815, 80.2180],
    },
  ],

  waterBodies: [
    {
      name: "Adyar River",
      position: [13.0067, 80.2570],
    },
    {
      name: "Cooum River",
      position: [13.0700, 80.2700],
    },
  ],
};

const floodZones = [
  {
    name: "Velachery Critical Flood Zone",
    positions: [
      [12.9680, 80.2100],
      [12.9800, 80.2200],
      [12.9750, 80.2400],
      [12.9580, 80.2300],
    ],
    risk: "CRITICAL",
  },

  {
    name: "Adyar High Risk Zone",
    positions: [
      [13.0000, 80.2450],
      [13.0150, 80.2500],
      [13.0100, 80.2700],
      [12.9950, 80.2650],
    ],
    risk: "HIGH",
  },
];

const evacuationRoutes = [
  {
    id: "R01",
    name: "Route A",
    positions: [
      [12.9680, 80.2100],
      [12.9900, 80.2300],
      [13.0200, 80.2450],
    ],
  },

  {
    id: "R02",
    name: "Route B — Recommended",
    positions: [
      [12.9680, 80.2100],
      [12.9950, 80.2500],
      [13.0300, 80.2700],
    ],
  },

  {
    id: "R03",
    name: "Route C",
    positions: [
      [12.9680, 80.2100],
      [13.0000, 80.2200],
      [13.0400, 80.2500],
    ],
  },
];


const makeMapIcon = (emoji, type) =>
  divIcon({
    className: "custom-leaflet-icon",
    html: `<div class="marker-bubble ${type}">${emoji}</div>`,
    iconSize: [40, 40],
    iconAnchor: [20, 20],
    popupAnchor: [0, -20],
  });

const hospitalIcon = makeMapIcon("🏥", "hospital-pin");
const shelterIcon = makeMapIcon("⛑️", "shelter-pin");
const vehicleIcon = makeMapIcon("🚑", "vehicle-pin");


// RESQTWIN MAP STYLES

// RESQTWIN MAP STYLES

const mapTileLayers = {
  Standard: {
    url: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
    attribution: "&copy; OpenStreetMap contributors",
  },

  Dark: {
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    attribution: "Tiles &copy; Esri",
  },

  Satellite: {
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attribution: "Tiles &copy; Esri and its data providers",
  },
};

function MapController({ onReady }) {
  const map = useMap();

  useEffect(() => {
    onReady(map);
  }, [map, onReady]);

  return null;
}

function MapMeasurementHandler({
  active,
  onPoint,
  routeSelectionMode,
  onRoutePoint,
}) {
  useMapEvents({
    click(event) {
      const point = [event.latlng.lat, event.latlng.lng];

      // Route selection takes priority over distance measurement.
      if (routeSelectionMode) {
        onRoutePoint(point);
        return;
      }

      if (active) {
        onPoint(point);
      }
    },
  });

  return null;
}

function FacilityClusterLayer({
  facilityData,
  showHospitals,
  showShelters,
}) {
  const map = useMap();

  useEffect(() => {
    if (!facilityData?.features) return;

    // Hospital cluster group
    const hospitalGroup = L.markerClusterGroup({
      showCoverageOnHover: false,
      zoomToBoundsOnClick: true,
      spiderfyOnMaxZoom: true,
      maxClusterRadius: 55,

      iconCreateFunction: (cluster) =>
        L.divIcon({
          className: "cluster-icon-wrapper",
          html: `
            <div class="cluster-bubble hospital-cluster">
              ${cluster.getChildCount()}
            </div>
          `,
          iconSize: [48, 48],
          iconAnchor: [24, 24],
        }),
    });

    // Relief centre cluster group
    const shelterGroup = L.markerClusterGroup({
      showCoverageOnHover: false,
      zoomToBoundsOnClick: true,
      spiderfyOnMaxZoom: true,
      maxClusterRadius: 55,

      iconCreateFunction: (cluster) =>
        L.divIcon({
          className: "cluster-icon-wrapper",
          html: `
            <div class="cluster-bubble shelter-cluster">
              ${cluster.getChildCount()}
            </div>
          `,
          iconSize: [48, 48],
          iconAnchor: [24, 24],
        }),
    });

    // Create safe popup content
    const createPopup = (properties, type) => {
      const container = document.createElement("div");

      const heading = document.createElement("h3");
      heading.textContent =
        properties.name || type;

      container.appendChild(heading);

      const details = [
        ["Type", type],
        ["Region", properties.region || "Not available"],
        ["Source", properties.source || "Not available"],
        [
          "Review required",
          properties.needs_review ? "Yes" : "No",
        ],
      ];

      if (type === "Relief Centre") {
        details.push([
          "Capacity",
          properties.capacity || "Not available",
        ]);

        details.push([
          "Contact",
          properties.contact_number || "Not available",
        ]);
      }

      details.forEach(([label, value]) => {
        const paragraph = document.createElement("p");
        paragraph.textContent = `${label}: ${value}`;
        container.appendChild(paragraph);
      });

      return container;
    };

    // Add facilities to their respective groups
    facilityData.features.forEach((feature, index) => {
      if (
        feature.geometry?.type !== "Point" ||
        !feature.geometry.coordinates
      ) {
        return;
      }

      const properties = feature.properties || {};
      const [longitude, latitude] =
        feature.geometry.coordinates;

      if (
        !Number.isFinite(latitude) ||
        !Number.isFinite(longitude) ||
        latitude < -90 ||
        latitude > 90 ||
        longitude < -180 ||
        longitude > 180
      ) {
        return;
      }

      const type = properties.facility_type;

      let marker;
      let group;

      if (type === "hospital") {
        marker = L.marker([latitude, longitude], {
          icon: hospitalIcon,
        });

        group = hospitalGroup;
      } else if (type === "relief_centre") {
        marker = L.marker([latitude, longitude], {
          icon: shelterIcon,
        });

        group = shelterGroup;
      } else {
        return;
      }

      const name =
        properties.name ||
        (type === "hospital" ? "Hospital" : "Relief Centre");

      marker.bindTooltip(name, {
        direction: "top",
        offset: [0, -18],
        opacity: 1,
        className: "resqnet-tooltip",
      });

      marker.bindPopup(
        createPopup(
          properties,
          type === "hospital" ? "Hospital" : "Relief Centre"
        )
      );

      marker.addTo(group);
    });

    // Add groups according to layer visibility
    if (showHospitals) {
      hospitalGroup.addTo(map);
    }

    if (showShelters) {
      shelterGroup.addTo(map);
    }

    // Clean up when component updates or unmounts
    return () => {
      if (map.hasLayer(hospitalGroup)) {
        map.removeLayer(hospitalGroup);
      }

      if (map.hasLayer(shelterGroup)) {
        map.removeLayer(shelterGroup);
      }
    };
  }, [
    map,
    facilityData,
    showHospitals,
    showShelters,
  ]);

  return null;
}


function App() {
  const [activeTab, setActiveTab] = useState("Emergency Response");
  const floodEvidence = useFloodEvidence();
  const {
    run: floodRun,
    bounds: floodBounds,
    error: floodError,
    loading: floodLoading,
  } = floodEvidence;
  const [layersOpen, setLayersOpen] = useState(false);
  const [activeLayer, setActiveLayer] = useState(null);
  const [selectedFeature, setSelectedFeature] = useState(null);
  const [showSituation, setShowSituation] = useState(true);
  const [showRoutes, setShowRoutes] = useState(true);
  const [selectedRoute, setSelectedRoute] = useState("R02");
  const [showSettings, setShowSettings] = useState(false);
  const [showAlerts, setShowAlerts] = useState(false);
  const [search, setSearch] = useState("");
  const [searchMessage, setSearchMessage] = useState("");
  const [mapMode, setMapMode] = useState("Standard");
  const [notifications, setNotifications] = useState(true);
  const [confidence, setConfidence] = useState(true);
  const [mapInstance, setMapInstance] = useState(null);
  const [facilityData, setFacilityData] = useState(null);
  const [facilityLoading, setFacilityLoading] = useState(true);
  const [facilityError, setFacilityError] = useState("");
  const [baselineRoute, setBaselineRoute] = useState(null);
  const [floodRoute, setFloodRoute] = useState(null);
  const [routeMode, setRouteMode] = useState("both");
  const [routeLoading, setRouteLoading] = useState(false);
  const [routeError, setRouteError] = useState("");
  const [routeResult, setRouteResult] = useState(null);
  const [routeOrigin, setRouteOrigin] = useState(null);
  const [routeDestination, setRouteDestination] = useState(null);
  const [routeSelectionMode, setRouteSelectionMode] = useState(null);
  const [routePanelMode, setRoutePanelMode] = useState("compare");
  const [facilityFilter, setFacilityFilter] = useState("both");
  const [scenarioHorizon, setScenarioHorizon] = useState("1h");
  const [scenarioManifest, setScenarioManifest] = useState(null);
  const [scenarioError, setScenarioError] = useState("");
  const [nearbyFacilities, setNearbyFacilities] = useState([]);
  const [nearbyFacilitiesLoading, setNearbyFacilitiesLoading] = useState(false);
  const [nearbyRouteLoadingId, setNearbyRouteLoadingId] = useState(null);
  const [nearbyFacilitiesError, setNearbyFacilitiesError] = useState("");
  const [selectedNearbyFacilityId, setSelectedNearbyFacilityId] = useState(null);
  const [locationLoading, setLocationLoading] = useState(false);
  const [measureMode, setMeasureMode] = useState(false);
  const [measurePoints, setMeasurePoints] = useState([]);
  const [floodHotspots, setFloodHotspots] = useState(null);
  const [hotspotsLoading, setHotspotsLoading] = useState(false);
  const [hotspotsError, setHotspotsError] = useState("");
  const [postgisStatus, setPostgisStatus] = useState(null);
  const [postgisLoading, setPostgisLoading] = useState(true);
  const [postgisError, setPostgisError] = useState("");

  useEffect(() => {
    let cancelled = false;
    fetch("/api/v1/flood-intelligence/spatial-scenarios/latest", { cache: "no-store" })
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Scenario layers are unavailable.");
        if (!cancelled) setScenarioManifest(data);
      })
      .catch((error) => { if (!cancelled) setScenarioError(error.message || "Scenario layers are unavailable."); });
    return () => { cancelled = true; };
  }, [floodRun?.run_id]);



// LOAD HOSPITALS AND RELIEF CENTRES
useEffect(() => {
  const loadFacilities = async () => {
    try {
      setFacilityLoading(true);
      setFacilityError("");

      const response = await fetch(
        "/data/facilities_validated.geojson"
      );

      if (!response.ok) {
        throw new Error("Unable to load facility data");
      }

      const data = await response.json();

      setFacilityData(data);

      console.log(
        "Facilities loaded:",
        data.features.length
      );

      console.log(
        "Facility types:",
        [...new Set(
          data.features.map(
            (feature) => feature.properties.facility_type
          )
        )]
      );

    } catch (error) {
      console.error("Facility loading error:", error);
      setFacilityError(error.message);
    } finally {
      setFacilityLoading(false);
    }
  };

  loadFacilities();
}, []);

// Load spatially aggregated U-Net flood-indication hotspots for the current saved run.
// These are model-derived indications, not live observations or neighbourhood rain forecasts.
useEffect(() => {
  const runId = floodRun?.run_id;
  let cancelled = false;

  if (!runId) {
    setFloodHotspots(null);
    setHotspotsError("");
    setHotspotsLoading(false);
    return () => { cancelled = true; };
  }

  const loadHotspots = async () => {
    setHotspotsLoading(true);
    setHotspotsError("");
    try {
      const response = await fetch(
        `/api/v1/flood-intelligence/hotspots/${runId}.geojson?merge_gap_m=40&limit=250`,
        { cache: "no-store" }
      );
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Could not load U-Net flood hotspots.");
      }
      if (!cancelled) setFloodHotspots(data);
    } catch (error) {
      if (!cancelled) {
        setFloodHotspots(null);
        setHotspotsError(error.message || "Could not load U-Net flood hotspots.");
      }
    } finally {
      if (!cancelled) setHotspotsLoading(false);
    }
  };

  loadHotspots();
  return () => { cancelled = true; };
}, [floodRun?.run_id]);

// Check the actual PostGIS connection separately from NetworkX shortest-path routing.
useEffect(() => {
  let cancelled = false;
  const checkPostgis = async () => {
    setPostgisLoading(true);
    setPostgisError("");
    try {
      const response = await fetch("/api/v1/geospatial/health", { cache: "no-store" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "PostGIS health check failed.");
      if (!cancelled) setPostgisStatus(data);
    } catch (error) {
      if (!cancelled) {
        setPostgisStatus(null);
        setPostgisError(error.message || "PostGIS is unavailable.");
      }
    } finally {
      if (!cancelled) setPostgisLoading(false);
    }
  };
  checkPostgis();
  return () => { cancelled = true; };
}, []);

  const [visibleLayers, setVisibleLayers] = useState({

    
  spatialScenario: true,
  spatialScenarioScore: false,
  spatialScenarioUncertainty: false,
  spatialScenarioQuality: false,
  floodRisk: false,
  unetProbability: false,
  unetMask: false,
  unetEntropy: false,
  unetConfidence: false,
  waterBodies: false,
  waterDepth: false,
  rivers: false,

  evacuationRoutes: false,
  floodedRoads: false,
  traffic: false,

  hospitals: true,
  shelters: true,
  emergencyVehicles: false,

  populationDensity: false,
  populationAtRisk: false,

  satellite: false,
  floodMask: false,

  aiRisk: false,
});

// Surface the latest U-Net result on the response map as soon as an
// assessment is loaded or completed, while keeping the rainfall scenario separate.
useEffect(() => {
  if (floodRun?.run_id) {
    setVisibleLayers((previous) => ({
      ...previous,
      unetProbability: true,
      floodRisk: true,
    }));
  }
}, [floodRun?.run_id]);


const toggleLayer = (layerKey) => {
  setVisibleLayers((prev) => ({
    ...prev,
    [layerKey]: !prev[layerKey],
  }));
};


    // CALCULATE TOTAL MEASURED DISTANCE

const measuredDistance = measurePoints.reduce(
  (total, point, index) => {
    if (index === 0 || !mapInstance) return total;

    const previousPoint = measurePoints[index - 1];

    return total + mapInstance.distance(
      previousPoint,
      point
    );
  },
  0
);

const formattedDistance =
  measuredDistance >= 1000
    ? `${(measuredDistance / 1000).toFixed(2)} km`
    : `${measuredDistance.toFixed(0)} m`;

    // VERIFIED FACILITY COUNTS FROM LOADED GEOJSON

const facilityCounts = (facilityData?.features || []).reduce(
  (counts, feature) => {
    const type = feature.properties?.facility_type;

    if (type === "hospital") {
      counts.hospitals += 1;
    }

    if (type === "relief_centre") {
      counts.reliefCentres += 1;
    }

    return counts;
  },
  {
    hospitals: 0,
    reliefCentres: 0,
  }
);

  // The flood layer is the latest saved probability raster, not a live inference trigger.
  const floodRasterStatus = visibleLayers.floodRisk && floodRun?.run_id
    ? "Loaded"
    : "Off";
  const activeMapLayerCount = Object.values(visibleLayers).filter(Boolean).length;
  const hotspotFeatures = Array.isArray(floodHotspots?.features) ? floodHotspots.features : [];
  const hotspotCount = hotspotFeatures.length;

  const selectFeature = (feature) => {
    setSelectedFeature(feature);
  };



const handleMapSearch = () => {
  const query = search.trim().toLowerCase();

  if (!query) {
    setSearchMessage("Enter a hospital or relief centre name.");
    return;
  }

  if (!facilityData?.features?.length) {
    setSearchMessage("Facility data is not available yet.");
    return;
  }

  const match = facilityData.features.find((feature) => {
    const properties = feature.properties || {};

    const searchableText = [
      properties.name,
      properties.region,
      properties.facility_type,
      properties.address,
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();

    return searchableText.includes(query);
  });

  if (!match || match.geometry?.type !== "Point") {
    setSearchMessage("No matching facility found.");
    return;
  }

  const [longitude, latitude] = match.geometry.coordinates;

  if (
    !Number.isFinite(latitude) ||
    !Number.isFinite(longitude) ||
    latitude < -90 ||
    latitude > 90 ||
    longitude < -180 ||
    longitude > 180
  ) {
    setSearchMessage("The facility has invalid map coordinates.");
    return;
  }

  if (mapInstance) {
    mapInstance.flyTo([latitude, longitude], 16, {
      animate: true,
      duration: 1.2,
    });
  }

  const facilityName =
    match.properties?.name || "Selected facility";

  setSelectedFeature({
    title: facilityName,
    type:
      match.properties?.facility_type === "hospital"
        ? "Hospital"
        : "Relief Centre",
    region: match.properties?.region || null,
    position: [latitude, longitude],
  });

  setSearchMessage(`Showing ${facilityName} on the map.`);
};

const handleRoutePoint = (point) => {
  if (routeSelectionMode === "origin" || routeSelectionMode === "facility-origin") {
    setRouteOrigin(point);
    setNearbyFacilities([]);
    setSelectedNearbyFacilityId(null);
    setBaselineRoute(null);
    setFloodRoute(null);
    setRouteDestination(null);
    setRouteResult(null);
  } else if (routeSelectionMode === "destination") {
    setRouteDestination(point);
  }

  setRouteSelectionMode(null);
  setRouteError("");
};

const handleUseCurrentLocation = () => {
  if (!navigator.geolocation) {
    setNearbyFacilitiesError("Location services are not supported by this browser.");
    return;
  }

  setLocationLoading(true);
  setNearbyFacilitiesError("");
  navigator.geolocation.getCurrentPosition(
    ({ coords }) => {
      const point = [coords.latitude, coords.longitude];
      setRouteOrigin(point);
      setRouteSelectionMode(null);
      setNearbyFacilities([]);
      setSelectedNearbyFacilityId(null);
      setBaselineRoute(null);
      setFloodRoute(null);
      setRouteDestination(null);
      setRouteResult(null);
      setLocationLoading(false);
      if (mapInstance) mapInstance.flyTo(point, 14, { animate: true, duration: 1.2 });
    },
    (error) => {
      setLocationLoading(false);
      setNearbyFacilitiesError(
        error.code === 1
          ? "Allow location access in your browser, or choose an origin on the map."
          : "Could not determine your location. Choose an origin on the map instead."
      );
    },
    { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 }
  );
};

const fetchNearbyFacilityRoutes = async (origin, facility) => {
  const routeResponse = await fetch("/api/v1/routing/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      origin: { latitude: origin[0], longitude: origin[1] },
      destination: { latitude: facility.position[0], longitude: facility.position[1] },
      scenario_horizon: scenarioHorizon,
    }),
  });
  const routeData = await routeResponse.json();
  if (!routeResponse.ok) {
    throw new Error(typeof routeData.detail === "string" ? routeData.detail : "Could not calculate the route from your starting point.");
  }
  if (routeData.flood_aware_route?.status !== "ROUTE_FOUND" || !routeData.flood_aware_route?.geometry) {
    throw new Error(routeData.flood_aware_route?.message || "No flood-aware route is available for this facility.");
  }

  const blockedSegment = routeData.flood_aware_route.geometry.features?.some((feature) => {
    const properties = feature.properties || {};
    return String(properties.flood_status || "").toUpperCase() === "BLOCKED" || properties.flood_blocked === true;
  });
  if (blockedSegment) {
    throw new Error("This route includes a blocked road segment. Choose another nearby facility.");
  }
  return routeData;
};

const handleFindNearbyFacilities = async () => {
  if (!routeOrigin) {
    setNearbyFacilitiesError("Set your starting point with GPS or choose a point on the map.");
    return;
  }
  if (!facilityData?.features?.length) {
    setNearbyFacilitiesError("The facility map data is still loading.");
    return;
  }

  setNearbyFacilitiesLoading(true);
  setNearbyFacilitiesError("");
  setNearbyFacilities([]);
  setSelectedNearbyFacilityId(null);
  setBaselineRoute(null);
  setFloodRoute(null);

  try {
    const response = await fetch("/api/v1/facilities/nearest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        latitude: routeOrigin[0],
        longitude: routeOrigin[1],
        top_k: 5,
        scenario_horizon: scenarioHorizon,
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "Facility search could not be completed.");
    }

    const facilityTypes = facilityFilter === "both"
      ? ["hospitals", "relief_centres"]
      : [facilityFilter === "hospital" ? "hospitals" : "relief_centres"];
    const ranked = facilityTypes
      .flatMap((type) => data.flood_aware?.[type] || [])
      .filter((item) => Number.isFinite(Number(item.estimated_total_time_min)))
      .filter((item) => !["no", "closed", "inactive", "demolished", "not operational", "non operational", "non-operational"].includes(String(item.source_status || "").trim().toLowerCase()))
      .sort((a, b) => Number(a.estimated_total_time_min) - Number(b.estimated_total_time_min))
      .slice(0, 5)
      .map((item) => {
        const feature = facilityData.features.find((candidate) => {
          const properties = candidate.properties || {};
          return String(properties.facility_id ?? properties.objectid ?? properties.s_no) === String(item.facility_id);
        });
        const [longitude, latitude] = feature?.geometry?.coordinates || [];
        if (!Number.isFinite(Number(latitude)) || !Number.isFinite(Number(longitude))) return null;
        return { ...item, position: [Number(latitude), Number(longitude)] };
      })
      .filter(Boolean);

    if (!ranked.length) {
      setNearbyFacilitiesError("No reachable facilities matched this filter from the selected origin.");
      return;
    }

    const routed = await Promise.all(ranked.map(async (facility) => {
      try {
        return { ...facility, routes: await fetchNearbyFacilityRoutes(routeOrigin, facility) };
      } catch {
        return null;
      }
    }));

    const available = routed.filter(Boolean);
    setNearbyFacilities(available);
    if (!available.length) {
      setNearbyFacilitiesError("Facilities were found, but no flood-aware route could be drawn for them.");
      return;
    }

    const first = available[0];
    setSelectedNearbyFacilityId(first.facility_id);
    setBaselineRoute(first.routes.osm_route?.geometry ?? null);
    setFloodRoute(first.routes.flood_aware_route.geometry);
    setShowRoutes(true);
    setRouteMode("flood");
    setVisibleLayers((previous) => ({ ...previous, evacuationRoutes: true }));
    const routeCoordinates = first.routes.flood_aware_route.geometry.features.flatMap((feature) => {
      const geometry = feature.geometry;
      if (geometry?.type === "LineString") return geometry.coordinates.map(([lng, lat]) => [lat, lng]);
      if (geometry?.type === "MultiLineString") return geometry.coordinates.flatMap((line) => line.map(([lng, lat]) => [lat, lng]));
      return [];
    });
    if (mapInstance && routeCoordinates.length) mapInstance.fitBounds(routeCoordinates, { padding: [55, 55], maxZoom: 15 });
  } catch (error) {
    setNearbyFacilitiesError(error.message || "Unable to find nearby facilities.");
  } finally {
    setNearbyFacilitiesLoading(false);
  }
};

const handleSelectNearbyFacility = async (facility) => {
  if (!routeOrigin || nearbyRouteLoadingId) return;
  setNearbyRouteLoadingId(facility.facility_id);
  setNearbyFacilitiesError("");
  setSelectedNearbyFacilityId(facility.facility_id);
  setBaselineRoute(null);
  setFloodRoute(null);
  try {
    const routes = await fetchNearbyFacilityRoutes(routeOrigin, facility);
    setNearbyFacilities((current) => current.map((item) => (
      String(item.facility_id) === String(facility.facility_id) ? { ...item, routes } : item
    )));
    setBaselineRoute(routes.osm_route?.geometry ?? null);
    setFloodRoute(routes.flood_aware_route.geometry);
    setRouteMode("flood");
    setShowRoutes(true);
    setVisibleLayers((previous) => ({ ...previous, evacuationRoutes: true }));
    const routeCoordinates = routes.flood_aware_route.geometry.features?.flatMap((feature) => {
      const geometry = feature.geometry;
      if (geometry?.type === "LineString") return geometry.coordinates.map(([lng, lat]) => [lat, lng]);
      if (geometry?.type === "MultiLineString") return geometry.coordinates.flatMap((line) => line.map(([lng, lat]) => [lat, lng]));
      return [];
    }) || [];
    if (mapInstance && routeCoordinates.length) mapInstance.fitBounds(routeCoordinates, { padding: [55, 55], maxZoom: 15 });
  } catch (error) {
    setNearbyFacilitiesError(error.message || "Unable to calculate this route from the selected origin.");
  } finally {
    setNearbyRouteLoadingId(null);
  }
};

const handleCompareRoutes = async () => {
  if (!routeOrigin || !routeDestination) {
    setRouteError("Select both an origin and a destination on the map.");
    return;
  }

  try {
    setRouteLoading(true);
    setRouteError("");
    setRouteResult(null);
    setBaselineRoute(null);
    setFloodRoute(null);

    const response = await fetch("/api/v1/routing/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        origin: {
          latitude: routeOrigin[0],
          longitude: routeOrigin[1],
        },
        destination: {
          latitude: routeDestination[0],
          longitude: routeDestination[1],
        },
        scenario_horizon: scenarioHorizon,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      const detail = typeof data.detail === "string"
        ? data.detail
        : "The routing API returned an error.";
      throw new Error(detail);
    }

    setRouteResult(data);
    setBaselineRoute(data.osm_route?.geometry ?? null);
    setFloodRoute(data.flood_aware_route?.geometry ?? null);
    setShowRoutes(true);
    setVisibleLayers((previous) => ({
      ...previous,
      evacuationRoutes: true,
    }));

    if (
      !data.osm_route?.geometry &&
      !data.flood_aware_route?.geometry
    ) {
      setRouteError("The API responded, but no route geometry was returned.");
    }
  } catch (error) {
    console.error("Route comparison error:", error);
    setRouteError(error.message || "Unable to calculate routes.");
  } finally {
    setRouteLoading(false);
  }
};

const clearRouteSelection = () => {
  setRouteOrigin(null);
  setRouteDestination(null);
  setRouteSelectionMode(null);
  setBaselineRoute(null);
  setFloodRoute(null);
  setRouteResult(null);
  setRouteError("");
  setRouteLoading(false);
  setNearbyFacilities([]);
  setSelectedNearbyFacilityId(null);
  setNearbyFacilitiesError("");
};

const formatRouteMetric = (value, suffix) =>
  Number.isFinite(Number(value)) ? `${Number(value).toFixed(2)} ${suffix}` : "—";


  return (
    <div className="app">

      {/* ================= HEADER ================= */}

      <header className="top-header">
        <div className="brand">
          <div className="brand-mark">
            <span>R</span>
          </div>

          <div>
            <div className="brand-name">RESQTWIN</div>
            <div className="brand-subtitle">
              FLOOD INTELLIGENCE · CHENNAI
            </div>
          </div>
        </div>

        <div className="header-actions">

          <button
            className={`header-icon ${showAlerts ? "active" : ""}`}
            onClick={() => setShowAlerts(!showAlerts)}
            title="Alerts"
          >
            <span className="notification-dot"></span>
            🔔
          </button>

          <button
            className="header-icon"
            onClick={() => setShowSettings(true)}
            title="Settings"
          >
            ⚙
          </button>

</div>
</header>

      {/* ================= NAVIGATION ================= */}

      <nav className="main-nav" aria-label="Primary navigation">
        {[
          "Emergency Response",
          "Flood Analysis",
        ].map((tab) => (
          <button
            key={tab}
            className={activeTab === tab ? "nav-active" : ""}
            onClick={() => setActiveTab(tab)}
          >
            {tab}
          </button>
        ))}
      </nav>

      {/* ================= ALERT PANEL ================= */}

      {showAlerts && (
        <div className="alerts-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">SYSTEM OVERVIEW</span>
              <h3>Network status</h3>
            </div>

            <button onClick={() => setShowAlerts(false)}>×</button>
          </div>

          <div className="alert-item normal"><span className="alert-symbol">⌖</span><div><strong>Facility network</strong><p>{facilityLoading ? "Loading facility locations" : facilityError ? "Facility locations unavailable" : `${facilityCounts.hospitals + facilityCounts.reliefCentres} locations available on the map`}</p></div></div>
          <div className="alert-item normal"><span className="alert-symbol">◉</span><div><strong>Flood map</strong><p>{floodLoading ? "Updating Chennai flood layers" : floodRun?.run_id ? "Latest flood layers are ready" : "Ready for assessment"}</p></div></div>
          <div className="alert-item normal"><span className="alert-symbol">⌘</span><div><strong>Spatial services</strong><p>{postgisLoading ? "Checking spatial services" : postgisStatus?.status === "ready" ? "Spatial services ready" : "Spatial services status unavailable"}</p></div></div>
        </div>
      )}

      {/* ================= MAIN ================= */}

      {activeTab === "Flood Analysis" ? (
    <main className="app-main" id="main-content">
    <FloodAnalysis evidence={floodEvidence} />
    </main>
      ) : (
      <main className="app-main" id="main-content">

        {/* PAGE TITLE */}

        <section className="command-intro">
          <div>
            <div className="location-label">
              <span className="pulse"></span>
              CHENNAI · TAMIL NADU · STUDY AREA
            </div>

            <h1>
              Emergency
              <br />
              <span>Response.</span>
            </h1>

            <p>
              Chennai flood outlooks, satellite-indicated zones and emergency facilities
              in one response workspace. Compare routes and find nearby care centres.
            </p>
          </div>

          <div className="intro-status">
            <div className="live-clock">OPERATIONAL WORKSPACE</div>
            <strong>Chennai study area</strong>
            <span>Emergency mapping · Chennai, Tamil Nadu</span>
          </div>
        </section>

        {/* ================= MAP WORKSPACE ================= */}
 <section className="map-workspace">

  {/* MAP SEARCH */}
  <div className="map-search">
    <span className="map-search-icon" aria-hidden="true"><svg viewBox="0 0 24 24" focusable="false"><circle cx="10.8" cy="10.8" r="6.6" /><path d="m16 16 4.2 4.2" /></svg></span>

    <input
      type="text"
      placeholder="Search hospitals or relief centres..."
      value={search}
      onChange={(e) => {
        setSearch(e.target.value);
        setSearchMessage("");
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          handleMapSearch();
        }
      }}
    />

    {search && (
      <button
        className="clear-search"
        onClick={() => {
          setSearch("");
          setSearchMessage("");
          setSelectedFeature(null);
        }}
        title="Clear search"
      >
        ×
      </button>
    )}

    <button
      className="search-button"
      onClick={handleMapSearch}
    >
      Search
    </button>
  </div>

  {searchMessage && (
    <div className="search-feedback">
      {searchMessage}
    </div>
  )}

  <div className={`map ${measureMode ? "measure-active" : ""}`}>


    {facilityLoading && (
    <div className="map-data-status">
      Loading hospitals and relief centres...
    </div>
  )}

  {!facilityLoading && facilityError && (
    <div className="map-data-status map-data-error">
      Unable to load facility data: {facilityError}
    </div>
  )}
  <MapContainer
    center={[13.0827, 80.2707]}
    zoom={11}
    scrollWheelZoom={true}
    style={{ width: "100%", height: "100%" }}
  >
    
<TileLayer {...mapTileLayers[mapMode]} />
{/* REAL U-NET FLOOD PREDICTION OVERLAY */}

{[
  ["risk_category", "spatialScenario"],
  ["risk_score", "spatialScenarioScore"],
  ["uncertainty", "spatialScenarioUncertainty"],
  ["data_quality", "spatialScenarioQuality"],
].map(([layer, key]) => scenarioManifest?.horizons?.[scenarioHorizon] && visibleLayers[key] && (
  <ImageOverlay key={`${scenarioManifest.run_id}-${scenarioHorizon}-${layer}`} url={scenarioManifest.horizons[scenarioHorizon].layers[layer]} bounds={scenarioManifest.horizons[scenarioHorizon].bounds} opacity={0.48} zIndex={350} />
))}
{[
  ["probability", "unetProbability"],
  ["mask", "unetMask"],
  ["entropy", "unetEntropy"],
  ["confidence", "unetConfidence"],
].map(([layer, key]) => (
  <FloodEvidenceOverlay key={layer} run={floodRun} bounds={floodBounds} layer={layer} opacity={0.48} visible={visibleLayers[key]} />
))}

{/* GROUPED U-NET FLOOD-INDICATION ZONES.
    Polygons are dissolved connected components of the saved mask; tiny
    isolated components remain as point markers. */}
{visibleLayers.floodRisk && hotspotFeatures.map((feature) => {
  const properties = feature.properties || {};
  const geometryType = feature.geometry?.type;
  const featureKey = feature.id || `${floodRun?.run_id || "run"}-${properties.flood_pixel_count || 0}`;
  const indicationColor = "#EAA35A";

  if (geometryType === "Point") {
    const [longitude, latitude] = feature.geometry.coordinates || [];
    if (!Number.isFinite(Number(latitude)) || !Number.isFinite(Number(longitude))) return null;
    return (
      <CircleMarker
        key={featureKey}
        center={[Number(latitude), Number(longitude)]}
        radius={5}
        pathOptions={{
          color: "#C17A42",
          weight: 1,
          fillColor: indicationColor,
          fillOpacity: 0.38,
          opacity: 0.78,
        }}
      >
        <Popup>
          <strong>Satellite flood zone</strong><br />
          Indication pixels: {Number(properties.flood_pixel_count || 0).toLocaleString("en-IN")}<br />
          Average flood probability: {Number(properties.mean_probability_of_flood_pixels || 0).toFixed(3)}
        </Popup>
      </CircleMarker>
    );
  }

  if (geometryType === "Polygon" || geometryType === "MultiPolygon") {
    return (
      <GeoJSON
        key={featureKey}
        data={feature}
        style={() => ({
          color: "#C17A42",
          weight: 1.4,
          opacity: 0.82,
          fillColor: indicationColor,
          fillOpacity: 0.24,
          lineJoin: "round",
        })}
        onEachFeature={bindHotspotPopup}
      />
    );
  }

  return null;
})}

    <MapController onReady={setMapInstance} />

    <MapMeasurementHandler
      active={measureMode}
      onPoint={(point) => {
        setMeasurePoints((previous) => [...previous, point]);
      }}
      routeSelectionMode={routeSelectionMode}
      onRoutePoint={handleRoutePoint}
    />

    {routeOrigin && (
      <CircleMarker
        center={routeOrigin}
        radius={9}
        pathOptions={{ color: "#ffffff", weight: 2, fillColor: "#22c55e", fillOpacity: 1 }}
      >
        <Tooltip permanent>ORIGIN</Tooltip>
      </CircleMarker>
    )}

    {routeDestination && (
      <CircleMarker
        center={routeDestination}
        radius={9}
        pathOptions={{ color: "#ffffff", weight: 2, fillColor: "#ef4444", fillOpacity: 1 }}
      >
        <Tooltip permanent>DESTINATION</Tooltip>
      </CircleMarker>
    )}


{/* CLUSTERED HOSPITAL AND RELIEF CENTRE MARKERS */}

<FacilityClusterLayer
  facilityData={facilityData}
  showHospitals={visibleLayers.hospitals}
  showShelters={visibleLayers.shelters}
/>

{nearbyFacilities.map((facility, index) => {
  const selected = String(selectedNearbyFacilityId) === String(facility.facility_id);
  return (
    <CircleMarker
      key={`nearby-${facility.facility_id}`}
      center={facility.position}
      radius={selected ? 11 : 8}
      pathOptions={{
        color: "#ffffff",
        weight: 2,
        fillColor: selected ? "#f2bf62" : "#2e9ec0",
        fillOpacity: 0.98,
      }}
    >
      <Tooltip permanent>{index + 1}</Tooltip>
      <Popup>
        <strong>{facility.name || (facility.facility_type === "hospital" ? "Hospital" : "Relief centre")}</strong><br />
        {facility.facility_type === "hospital" ? "Hospital" : "Relief centre"}<br />
        Flood-aware estimate: {Number(facility.estimated_total_time_min).toFixed(1)} min
      </Popup>
    </CircleMarker>
  );
})}

<></>
  

<></>



{/* EMERGENCY VEHICLES */}
{visibleLayers.emergencyVehicles &&
  chennaiFeatures.vehicles.map((vehicle) => (
  <Marker
  key={vehicle.name}
  position={vehicle.position}
  icon={vehicleIcon}
>
    <Popup>
      <strong>🚑 {vehicle.name}</strong>
      <br />
      Active rescue unit
    </Popup>
  </Marker>
))}


{/* WATER BODIES */}
{visibleLayers.waterBodies &&
  chennaiFeatures.waterBodies.map((water) => (
  <Circle
    key={water.name}
    center={water.position}
    radius={500}
    pathOptions={{
      color: "#00bcd4",
      fillColor: "#00bcd4",
      fillOpacity: 0.15,
      weight: 2,
    }}
  >
    <Popup>
      <strong>💧 {water.name}</strong>
      <br />
      Water body / drainage feature
    </Popup>
  </Circle>
))}

{/* EVACUATION ROUTES */}
{/* REAL BASELINE ROUTE */}
{visibleLayers.evacuationRoutes &&
  showRoutes &&
  baselineRoute &&
  (routeMode === "baseline" || routeMode === "both") && (
    <GeoJSON
      data={baselineRoute}
      style={() => ({
        color: "#38A5FF",
        weight: 5,
        opacity: 0.9,
      })}
    />
  )}

{/* REAL FLOOD SCENARIO ROUTE */}
{visibleLayers.evacuationRoutes &&
  showRoutes &&
  floodRoute &&
  (routeMode === "flood" || routeMode === "both") && (
    <GeoJSON
      data={floodRoute}
      style={() => ({
        color: "#FF594F",
        weight: 5,
        opacity: 0.95,
      })}
    />
  )}


{/* ================= MEASUREMENT OVERLAY ================= */}

{measurePoints.length >= 2 && (
  <Polyline
    positions={measurePoints}
    pathOptions={{
      color: "#38cfff",
      weight: 4,
      opacity: 0.95,
      dashArray: "8 7",
    }}
  />
)}

{measurePoints.map((point, index) => (
  <CircleMarker
    key={`measure-point-${index}`}
    center={point}
    radius={7}
    pathOptions={{
      color: "#ffffff",
      weight: 2,
      fillColor: "#00bfff",
      fillOpacity: 1,
    }}
  >
    <Tooltip permanent>
      Point {index + 1}
    </Tooltip>
  </CircleMarker>
))}


  </MapContainer>

  {visibleLayers.floodRisk && (
    <div className="ai-hotspot-legend" role="note">
      <strong>SATELLITE FLOOD ZONES</strong>
      <div className="ai-hotspot-legend-items">
        <span><i className="hotspot-dot indication" />{hotspotCount} displayed zones</span>
      </div>
      <small>Grouped zones from the latest satellite assessment.</small>
      {hotspotsLoading && <small>Updating map layer...</small>}
      {hotspotsError && <small className="hotspot-error">Map layer unavailable</small>}
      {!hotspotsLoading && !hotspotsError && hotspotFeatures.length === 0 && <small>No indication zones in the current assessment.</small>}
    </div>
  )}
</div>

{visibleLayers.spatialScenario && (
  <div className="scenario-map-legend" role="note">
    <strong>RAINFALL OUTLOOK · {scenarioHorizon.toUpperCase()}</strong>
    <small>{scenarioManifest?.horizons?.[scenarioHorizon]?.all_valid_rainfall_zero
      ? `No rain indicated in the provider forecast · updated ${new Date(scenarioManifest.retrieved_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}`
      : scenarioError
        ? "Showing the latest available Chennai rainfall outlook."
        : `Forecast-based outlook · updated ${scenarioManifest?.retrieved_at ? new Date(scenarioManifest.retrieved_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "with the latest assessment"}`}</small>
  </div>
)}

{selectedFeature && (
  <div className="selected-feature-panel">
    <div className="selected-feature-heading">
      <div>
        <span className="eyebrow">SELECTED FACILITY</span>
        <h3>{selectedFeature.title}</h3>
      </div>

      <button
        onClick={() => setSelectedFeature(null)}
        title="Close"
      >
        ×
      </button>
    </div>

    <p>{selectedFeature.type}</p>

    <p>Region: {selectedFeature.region}</p>

    <button
      className="feature-action"
      onClick={() => {
        if (mapInstance && selectedFeature.position) {
          mapInstance.flyTo(
            selectedFeature.position,
            16,
            { animate: true }
          );
        }
      }}
    >
      Locate on map
    </button>
  </div>
)}

          {/* MAP TOOLBAR */}

          <div className="map-toolbar">
            <button
              className={layersOpen ? "tool-active" : ""}
              onClick={() => setLayersOpen(!layersOpen)}
            >
              <span className="toolbar-filter-icon" aria-hidden="true"><svg viewBox="0 0 24 24" focusable="false"><path d="M4 5h16l-6.3 7.1v5.2l-3.4 1.7v-6.9L4 5Z" /></svg></span>
              Filter
            </button>

            <button
              className={showRoutes ? "tool-active" : ""}
              onClick={() => setShowRoutes(!showRoutes)}
            >
              <span>⇢</span>
              Routes
            </button>

            <button
  className={measureMode ? "tool-active" : ""}
  onClick={() => {
    setRouteSelectionMode(null);
    setMeasureMode((previous) => !previous);
  }}
>
  <span>⌁</span>
  {measureMode ? "Measuring..." : "Measure"}
</button>

            <button
  onClick={() => {
    if (mapInstance) {
      mapInstance.setView(
        [13.0827, 80.2707],
        12,
        { animate: true }
      );
    }
  }}
  title="Center map on Chennai"
>
  <span className="toolbar-center-icon" aria-hidden="true"><svg viewBox="0 0 24 24" focusable="false"><circle cx="12" cy="12" r="5.2" /><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3" /></svg></span>
  Center
</button>
          </div>

          {/* ROUTE COMPARISON PANEL */}
          <div className="route-selection-panel">
            <div className="route-panel-heading">
              <div>
                <span className="eyebrow">ROUTE PLANNING</span>
                <h3>{routePanelMode === "compare" ? "Compare routes" : "Nearby facilities"}</h3>
              </div>
              <button
                type="button"
                className="route-panel-close"
                onClick={() => setRouteSelectionMode(null)}
                title="Cancel map selection"
              >
                ×
              </button>
            </div>

            <div className="route-mode-tabs" role="tablist" aria-label="Route planning mode">
              <button type="button" className={routePanelMode === "compare" ? "active" : ""} onClick={() => setRoutePanelMode("compare")}>Compare routes</button>
              <button type="button" className={routePanelMode === "facilities" ? "active" : ""} onClick={() => setRoutePanelMode("facilities")}>Nearby facilities</button>
            </div>

            <label className="scenario-horizon-field">
              <span>Forecast horizon</span>
              <select value={scenarioHorizon} onChange={(event) => setScenarioHorizon(event.target.value)}>
                <option value="1h">1-hour outlook</option>
                <option value="3h">3-hour outlook</option>
                <option value="6h">6-hour outlook</option>
              </select>
            </label>

            {routePanelMode === "compare" ? <>
            <div className="route-point-group">
              <div className="route-point-summary">
                <strong className="origin-label">ORIGIN</strong>
                <span>
                  {routeOrigin
                    ? `${routeOrigin[0].toFixed(5)}, ${routeOrigin[1].toFixed(5)}`
                    : "Not selected"}
                </span>
              </div>
              <button
                type="button"
                className={`route-point-button origin-button ${routeSelectionMode === "origin" ? "selecting" : ""}`}
                onClick={() => {
                  setMeasureMode(false);
                  setRouteSelectionMode("origin");
                  setRouteError("");
                }}
              >
                {routeSelectionMode === "origin" ? "Click map to set origin…" : "Choose origin on map"}
              </button>
            </div>

            <div className="route-point-group">
              <div className="route-point-summary">
                <strong className="destination-label">DESTINATION</strong>
                <span>
                  {routeDestination
                    ? `${routeDestination[0].toFixed(5)}, ${routeDestination[1].toFixed(5)}`
                    : "Not selected"}
                </span>
              </div>
              <button
                type="button"
                className={`route-point-button destination-button ${routeSelectionMode === "destination" ? "selecting" : ""}`}
                onClick={() => {
                  setMeasureMode(false);
                  setRouteSelectionMode("destination");
                  setRouteError("");
                }}
              >
                {routeSelectionMode === "destination" ? "Click map to set destination…" : "Choose destination on map"}
              </button>
            </div>

            <div className="route-actions">
              <button
                type="button"
                className="route-compare-button"
                onClick={handleCompareRoutes}
                disabled={routeLoading || !routeOrigin || !routeDestination}
              >
                {routeLoading ? "Calculating…" : "Compare routes"}
              </button>
              <button
                type="button"
                className="route-clear-button"
                onClick={clearRouteSelection}
              >
                Clear
              </button>
            </div>

            {routeError && (
              <p role="alert" className="route-error">{routeError}</p>
            )}

            {routeResult && (
              <div className="route-results">
                <div className="route-result-status">
                  RESULT · {routeResult.status || "RESPONSE RECEIVED"}
                </div>
                {[
                  { label: "OSM baseline", result: routeResult.osm_route },
                  { label: "Risk-adjusted route", result: routeResult.flood_aware_route },
                ].map(({ label, result }) => (
                  <div key={label} className="route-result-row">
                    <strong>{label}</strong>
                    <span>
                      {result?.status || "Unavailable"} · {formatRouteMetric(result?.distance_km, "km")} · {formatRouteMetric(result?.travel_time_min, "min")}
                    </span>
                    {result?.message && <small>{result.message}</small>}
                  </div>
                ))}
                <small className="route-risk-note">Routes consider mapped satellite impacts and the selected rainfall outlook.</small>
                {routeResult.flood_graph_provenance && (
                  <div className="route-graph-provenance">
                    <strong>Route inputs</strong>
                    <span>Satellite flood zones · {scenarioHorizon} rainfall outlook</span>
                  </div>
                )}
                <label className="route-display-select">
                  Display
                  <select
                    value={routeMode}
                    onChange={(event) => setRouteMode(event.target.value)}
                  >
                    <option value="both">Both routes</option>
                    <option value="baseline">OSM baseline</option>
                    <option value="flood">Risk-adjusted route</option>
                  </select>
                </label>
              </div>
            )}
            </> : (
              <div className="nearby-facility-search">
                <p className="nearby-facility-intro">Find nearby hospitals and relief centres using your starting point and current map layers.</p>
                <div className="route-point-summary nearby-origin-summary">
                  <strong className="origin-label">STARTING POINT</strong>
                  <span>{routeOrigin ? `${routeOrigin[0].toFixed(5)}, ${routeOrigin[1].toFixed(5)}` : "Choose your location"}</span>
                </div>
                <div className="nearby-origin-actions">
                  <button type="button" className="route-point-button origin-button" onClick={handleUseCurrentLocation} disabled={locationLoading || Boolean(nearbyRouteLoadingId)}>
                    {locationLoading ? "Locating…" : "Use current GPS location"}
                  </button>
                  <button type="button" className={`nearby-map-origin ${routeSelectionMode === "facility-origin" ? "selecting" : ""}`} onClick={() => { setMeasureMode(false); setRouteSelectionMode("facility-origin"); setNearbyFacilitiesError(""); }} disabled={Boolean(nearbyRouteLoadingId)}>
                    {routeSelectionMode === "facility-origin" ? "Click the map to choose origin" : "Choose origin on map"}
                  </button>
                </div>
                <label className="nearby-filter-field">
                  <span>Facility type</span>
                  <select value={facilityFilter} onChange={(event) => setFacilityFilter(event.target.value)} disabled={Boolean(nearbyRouteLoadingId)}>
                    <option value="both">Hospitals and relief centres</option>
                    <option value="hospital">Hospitals</option>
                    <option value="relief_centre">Relief centres</option>
                  </select>
                </label>
                <button type="button" className="route-compare-button nearby-find-button" onClick={handleFindNearbyFacilities} disabled={nearbyFacilitiesLoading || Boolean(nearbyRouteLoadingId) || !routeOrigin}>
                  {nearbyFacilitiesLoading ? "Finding accessible facilities…" : "Find nearby facilities"}
                </button>
                {nearbyFacilitiesError && <p className="route-error" role="alert">{nearbyFacilitiesError}</p>}
                {nearbyFacilitiesLoading && <p className="nearby-loading-note">Finding reachable facilities…</p>}
                {nearbyFacilities.length > 0 && (
                  <div className="nearby-facility-results">
                    <div className="nearby-results-heading"><strong>Nearby reachable facilities</strong><span>{nearbyFacilities.length} found</span></div>
                    <label className="nearby-route-display">Show on map
                      <select value={routeMode} onChange={(event) => setRouteMode(event.target.value)} disabled={Boolean(nearbyRouteLoadingId)}>
                        <option value="flood">Risk-adjusted route</option>
                        <option value="baseline">OSM baseline</option>
                        <option value="both">Compare both</option>
                      </select>
                    </label>
                    {nearbyFacilities.map((facility, index) => {
                      const selected = String(selectedNearbyFacilityId) === String(facility.facility_id);
                      const typeLabel = facility.facility_type === "hospital" ? "Hospital" : "Relief centre";
                      const floodRouteResult = facility.routes?.flood_aware_route;
                      const routeDistance = floodRouteResult?.distance_km ?? facility.network_distance_km;
                      const routeTime = floodRouteResult?.travel_time_min ?? facility.estimated_total_time_min;
                      return (
                        <button type="button" key={`${facility.facility_id}-${facility.facility_node_id}`} className={`nearby-facility-card ${selected ? "selected" : ""}`} onClick={() => handleSelectNearbyFacility(facility)} disabled={Boolean(nearbyRouteLoadingId)}>
                          <span className="nearby-rank">{index + 1}</span>
                          <span className="nearby-facility-copy"><strong>{facility.name || typeLabel}</strong><small>{selected && nearbyRouteLoadingId ? "Calculating route from your origin..." : `${typeLabel} · ${Number(routeDistance).toFixed(2)} km · ${Number(routeTime).toFixed(1)} min`}</small>{!facility.recommendation_ready && <small className="nearby-review-note">Confirm facility status</small>}</span>
                          <span className="nearby-card-arrow">›</span>
                        </button>
                      );
                    })}
                    <small className="nearby-results-note">Up to five reachable facilities ranked by travel time.</small>
                  </div>
                )}
              </div>
            )}
          </div>

{selectedFeature && (
  <div className="selected-feature-panel">
    <div className="selected-feature-heading">
      <div>
        <span className="eyebrow">SELECTED FACILITY</span>
        <h3>{selectedFeature.title}</h3>
      </div>

      <button
        onClick={() => setSelectedFeature(null)}
        title="Close"
      >
        ×
      </button>
    </div>

    <p>{selectedFeature.type}</p>

    <p>
      Region: {selectedFeature.region}
    </p>

    <button
      className="feature-action"
      onClick={() => {
        if (mapInstance && selectedFeature.position) {
          mapInstance.flyTo(
            selectedFeature.position,
            16,
            { animate: true }
          );
        }
      }}
    >
      Locate on map
    </button>
  </div>
)}


{/* ================= MEASUREMENT PANEL ================= */}

{(measureMode || measurePoints.length > 0) && (
  <div className="measurement-panel">

    <div className="measurement-header">
      <div>
        <span className="eyebrow">GIS MAP TOOL</span>
        <h3>Distance Measurement</h3>
      </div>

      <button
        onClick={() => setMeasureMode(false)}
        title="Finish measurement"
      >
        ×
      </button>
    </div>

    <div className="measurement-result">
      <span>TOTAL DISTANCE</span>

      <strong>{formattedDistance}</strong>

      <small>
        {measurePoints.length} points selected
      </small>
    </div>

    <p>
      {measureMode
        ? "Click on the map to add measurement points."
        : "Measurement paused. Your line remains visible."}
    </p>

    <div className="measurement-actions">

      <button
        onClick={() => {
          setMeasurePoints([]);
          setMeasureMode(true);
        }}
      >
        Clear
      </button>

      <button
        onClick={() => setMeasureMode(false)}
      >
        Finish
      </button>

    </div>

  </div>
)}


          {/* ================= LAYER PANEL ================= */}

          {layersOpen && (
            <aside className="layers-panel">

              <div className="layers-header">
                <div>
                  <span className="eyebrow">MAP CONTROL</span>
                  <h3>Map filters</h3>
                </div>

                <button onClick={() => setLayersOpen(false)}>×</button>
              </div>

              <p className="layers-description">
                Choose which map layers to display.
              </p>

              <div className="layer-list">
                {Object.keys(layerData).map((layer) => (
                  <div key={layer}>

                    <button
                      className={`layer-category ${
                        activeLayer === layer ? "selected" : ""
                      }`}
                      onClick={() =>
                        setActiveLayer(
                          activeLayer === layer ? null : layer
                        )
                      }
                    >
                      <span className="layer-icon">{layer === "Flood & Water" && "≈"}{layer === "Routing" && "↗"}{layer === "Emergency Infrastructure" && "⌖"}</span>

                      <span>{layer}</span>

                      <span className="arrow">
                        {activeLayer === layer ? "⌃" : "›"}
                      </span>
                    </button>

                    

{activeLayer === layer && (
  <div className="sublayers">
    {layerData[layer].map((sub) => {
      const config = layerConfigByName[sub];

      return (
                        <label key={sub} title={config.description}>
          <input
            type="checkbox"
                            checked={Boolean(visibleLayers[config.key])}
                            onChange={() => toggleLayer(config.key)}
          />

          <span className="layer-name">{sub}</span>

                          <span className="layer-status available">
                            {config.status}
          </span>
        </label>
      );
    })}
  </div>
)}


                  </div>
                ))}
              </div>

            </aside>
          )}


          {/* ================= MAP LEGEND ================= */}

          <div className="map-legend-bar">
            <div className="map-legend-heading">
              <span className="eyebrow">MAP KEY</span>
              <strong>What you're seeing</strong>
            </div>

            <div className="map-legend-items">
              <div className="map-key-item">
                <span className="map-key-swatch risk-zone"></span>
                <span>Satellite flood indications</span>
              </div>
              <div className="map-key-item">
                <span className="map-key-swatch hospital"></span>
                <span>Hospitals</span>
              </div>
              <div className="map-key-item">
                <span className="map-key-swatch relief"></span>
                <span>Relief centres</span>
              </div>
              <div className="map-key-item">
                <span className="map-key-swatch water"></span>
                <span>Water bodies</span>
              </div>
              <div className="map-key-item">
                <span className="map-key-swatch route"></span>
                <span>Evacuation routes</span>
              </div>
            </div>

            <div className="map-risk-scale" aria-label="Map data context">
              <span>Chennai flood layers</span>
              <span>Mapped hospitals and relief centres</span>
            </div>
          </div>

        </section>

        {/* ================= OPERATIONAL STATUS ================= */}

<section className="metrics-section operational-metrics">

  <div className="metric-card">
    <span>HOSPITALS MAPPED</span>

    <strong>
      {facilityLoading
        ? "Loading..."
        : facilityError
        ? "Unavailable"
        : facilityCounts.hospitals.toLocaleString("en-IN")}
    </strong>

    <small>
      {facilityError
        ? "Facility data could not be loaded"
        : "From loaded facility dataset"}
    </small>
  </div>

  <div className="metric-card">
    <span>RELIEF CENTRES MAPPED</span>

    <strong>
      {facilityLoading
        ? "Loading..."
        : facilityError
        ? "Unavailable"
        : facilityCounts.reliefCentres.toLocaleString("en-IN")}
    </strong>

    <small>
      Facility locations in the Chennai dataset
    </small>
  </div>

  <div className="metric-card">
    <span>SATELLITE INDICATIONS</span>

    <strong>{floodRasterStatus}</strong>

    <small>{floodRun?.assessment_timestamp ? `Updated ${new Date(floodRun.assessment_timestamp).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}` : "Run an assessment to refresh layers"}</small>
  </div>

  <div className="metric-card">
    <span>SPATIAL SERVICES</span>

    <strong>
      {postgisLoading
        ? "Checking…"
        : postgisError
        ? "—"
        : postgisStatus?.status === "ready"
        ? "PostGIS ready"
        : postgisStatus?.postgis_available
        ? "Ready"
        : postgisStatus?.connected
        ? "PostgreSQL only"
        : "—"}
    </strong>

    <small>
      {postgisStatus?.status === "ready"
        ? `Database ${postgisStatus.database}; spatial functions, tables and geometry columns verified`
        : "Map and spatial queries"}
    </small>
  </div>

</section>

<section className="emergency-fusion-summary">
  <div className="emergency-fusion-copy">
    <span className="eyebrow">CHENNAI FLOOD OUTLOOK</span>
    <h3>
      {floodRun?.assessment_available
        ? "Flood assessment complete"
        : floodRun ? "Flood layers ready" : "Ready for a new assessment"}
    </h3>
    <p>
      {floodRun?.assessment_available
        ? "Explore satellite flood zones, rainfall outlooks and response routes for Chennai."
        : "Run a Chennai assessment to refresh flood layers and rainfall outlooks."}
    </p>
  </div>
  <div className="emergency-fusion-meta">
    <span>Rainfall outlook: <strong>{floodRun?.environmental_assessment?.risk_category || "Ready"}</strong></span>
    <span>Map layers: <strong>{floodRun?.run_id ? "Available" : "Ready"}</strong></span>
    <span>Assessment: <strong>{floodRun?.assessment_available ? "Complete" : "Ready"}</strong></span>
  </div>
</section>

        {/* ================= DECISION INTELLIGENCE ================= */}

{/* ================= OPERATIONAL DATA READINESS ================= */}

<section className="intelligence-section">

  <div className="section-heading">
    <div>
      <span className="eyebrow">CONTROL ROOM OVERVIEW</span>
      <h2>Response capabilities</h2>
    </div>
  </div>

  <div className="intelligence-grid">

    <div className="intel-card">
      <div className="intel-icon">🏥</div>

      <div>
        <span>FACILITY NETWORK</span>
        <h3>
          {facilityError
            ? "Facility network"
            : facilityLoading
            ? "Loading records"
            : "Facility data loaded"}
        </h3>

        <p>
          Search hospitals and relief centres across the Chennai study area.
        </p>
      </div>

      <strong>
        {facilityLoading
          ? "..."
          : facilityError
          ? "!"
          : "✓"}
      </strong>
    </div>

    <div className="intel-card">
      <div className="intel-icon">🛰</div>

      <div>
        <span>SATELLITE INTELLIGENCE</span>
        <h3>
          {floodLoading
            ? "Loading latest inference"
            : floodError
            ? "Satellite assessment"
            : floodRun
            ? "Stored inference available"
            : "No stored inference found"}
        </h3>

        <p>
          Explore Sentinel-1 flood-indication layers, model outputs and assessment history.
        </p>
      </div>

      <strong>{floodLoading ? "…" : floodError ? "!" : floodRun ? "✓" : "—"}</strong>
    </div>

    <div className="intel-card">
      <div className="intel-icon">🚑</div>

      <div>
        <span>EMERGENCY RESPONSE</span>
        <h3>Operational tools available</h3>

        <p>
          Compare route options, locate facilities and explore Chennai through an interactive map.
        </p>
      </div>

      <strong>↗</strong>
    </div>

  </div>

</section>

        {/* ================= SYSTEM WORKFLOW ================= */}

        <section className="workflow-section">

          <div className="section-heading">
            <div>
              <span className="eyebrow">RESQTWIN INTELLIGENCE PIPELINE</span>
              <h2>From observation to response.</h2>
            </div>
          </div>

          <div className="workflow">

            {[
              ["01", "OBSERVE", "Satellite, weather & geospatial data"],
              ["02", "ASSESS", "Flood indication and weather context"],
              ["03", "VISUALIZE", "Explore spatial intelligence layers"],
              ["04", "LOCATE", "Find response facilities"],
              ["05", "PLAN", "Compare route options"],
              ["06", "COORDINATE", "Support emergency response"],
            ].map(([number, title, text]) => (
              <div className="workflow-step" key={number}>

                <span className="step-number">{number}</span>

                <div>
                  <strong>{title}</strong>
                  <p>{text}</p>
                </div>

              </div>
            ))}

          </div>

        </section>

      </main>
    )}

      {/* ================= SETTINGS MODAL ================= */}

      {showSettings && (
        <div
          className="modal-backdrop"
          onClick={() => setShowSettings(false)}
        >

          <div
            className="settings-modal"
            onClick={(e) => e.stopPropagation()}
          >

            <div className="settings-header">
              <div>
                <span className="eyebrow">SYSTEM CONFIGURATION</span>
                <h2>Settings</h2>
              </div>

              <button onClick={() => setShowSettings(false)}>
                ×
              </button>
            </div>

            <div className="setting-group">

              <span className="setting-title">Map Style</span>

              <div className="setting-options">
                {["Standard", "Satellite", "Dark"].map((style) => (
                  <button
                    key={style}
                    className={mapMode === style ? "chosen" : ""}
                    onClick={() => setMapMode(style)}
                  >
                    {style}
                  </button>
                ))}
              </div>

            </div>

            <div className="setting-row">
              <div>
                <strong>Flood Alerts</strong>
                <small>Receive critical flood notifications</small>
              </div>

              <button
                className={`toggle ${notifications ? "on" : ""}`}
                onClick={() => setNotifications(!notifications)}
              >
                <span></span>
              </button>
            </div>

            <div className="setting-row">
              <div>
                <strong>Show Confidence</strong>
                <small>Display AI confidence values</small>
              </div>

              <button
                className={`toggle ${confidence ? "on" : ""}`}
                onClick={() => setConfidence(!confidence)}
              >
                <span></span>
              </button>
            </div>

            <div className="setting-row">
              <div>
                <strong>Risk Labels</strong>
                <small>Show risk classifications on map</small>
              </div>

              <button className="toggle on">
                <span></span>
              </button>
            </div>

            <div className="setting-footer">
              RESQTWIN DIGITAL TWIN · FRONTEND PREVIEW
            </div>

          </div>

        </div>
      )}

      {/* ================= FOOTER ================= */}

      <footer>

        <div>
          <strong>RESQTWIN</strong>
          <span>
            AI-Powered Digital Twin for Flood Prediction &
            Emergency Response
          </span>
        </div>

        <div className="footer-right">
          CHENNAI STUDY AREA · VIT-AP
        </div>

      </footer>

    </div>
  );
}


/* =========================================================
   FEATURE CARD
========================================================= */

function FeatureCard({ feature, onClose }) {

  const content = {

    flood: {
      label: "FLOOD ZONE",
      title: feature.title,
      status: "ILLUSTRATIVE",
      rows: [
        ["Risk Score", "0.87"],
        ["Water Depth", "1.4 m"],
        ["Flood Extent", "2.8 km²"],
        ["Confidence", "91%"],
      ],
      button: "View Analysis",
    },

    hospital: {
      label: "EMERGENCY INFRASTRUCTURE",
      title: feature.title,
      status: "DEMO DETAILS",
      rows: [
        ["Capacity", "68%"],
        ["Available Beds", "32"],
        ["Emergency Load", "MODERATE"],
        ["Ambulances", "4"],
      ],
      button: "Directions",
    },

    shelter: {
      label: "SAFE SHELTER",
      title: feature.title,
      status: "DEMO DETAILS",
      rows: [
        ["Total Capacity", "1,000"],
        ["Current Occupancy", "720"],
        ["Available", "280"],
        ["Flood Risk", "LOW"],
      ],
      button: "View Route",
    },

    vehicle: {
      label: "RESPONSE UNIT",
      title: feature.title,
      status: "DEMO DETAILS",
      rows: [
        ["Type", "Rescue Vehicle"],
        ["Destination", "Shelter #04"],
        ["ETA", "8 min"],
        ["Status", "En route"],
      ],
      button: "Track Vehicle",
    },

  }[feature.type];

  return (
    <div className="feature-card">

      <div className="feature-header">
        <span>{content.label} · DEMO</span>

        <button onClick={onClose}>×</button>
      </div>

      <h3>{content.title}</h3>

      <div className="feature-status">
        <span></span>
        {content.status}
      </div>

      <div className="feature-rows">

        {content.rows.map(([label, value]) => (
          <div key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
          </div>
        ))}

      </div>

      <button className="feature-action">
        {content.button} →
      </button>

    </div>
  );
}

export default App;
