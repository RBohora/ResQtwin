
import { useEffect } from "react";
import { useMap } from "react-leaflet";
import parseGeoraster from "georaster";
import GeoRasterLayer from "georaster-layer-for-leaflet";
import proj4 from "proj4";

proj4.defs(
  "EPSG:32644",
  "+proj=utm +zone=44 +datum=WGS84 +units=m +no_defs +type=crs"
);

globalThis.proj4 = proj4;

export default function AiRasterLayer({
  url,
  visible = true,
  opacity = 0.75,
  layerType = "probability",
}) {
  const map = useMap();

  useEffect(() => {
    if (!url || !visible) return;

    let cancelled = false;
    let rasterLayer = null;

    const loadRaster = async () => {
      try {
        const response = await fetch(url);

        if (!response.ok) {
          throw new Error(`Raster request failed: HTTP ${response.status}`);
        }

        const arrayBuffer = await response.arrayBuffer();
        const georaster = await parseGeoraster(arrayBuffer);
        console.log("RASTER DIAGNOSTICS:", {
  projection: georaster.projection,
  width: georaster.width,
  height: georaster.height,
  xmin: georaster.xmin,
  xmax: georaster.xmax,
  ymin: georaster.ymin,
  ymax: georaster.ymax,
  pixelWidth: georaster.pixelWidth,
  pixelHeight: georaster.pixelHeight,
  noDataValue: georaster.noDataValue,
  mins: georaster.mins,
  maxs: georaster.maxs,
      });

        // Correct the user-defined GeoTIFF CRS.
        georaster.projection = 32644;

        if (cancelled) return;

        const getColor = (values) => {
          const value = values[0];

          if (!Number.isFinite(value) || value < 0) return null;

          switch (layerType) {
            case "probability": {
              if (value > 1 || value < 0.2) return null;
              const alpha = 0.15 + value * 0.6;
              return `rgba(255, 55, 55, ${alpha})`;
            }

            case "mask":
              if (value < 0.5) return null;
              return "rgba(255, 75, 30, 0.8)";

            case "predictive_entropy":
              if (value > 1 || value < 0.05) return null;
              return `rgba(160, 80, 255, ${0.15 + value * 0.7})`;

            case "confidence_proxy":
              if (value > 1 || value < 0.05) return null;
              return `rgba(30, 210, 120, ${0.15 + value * 0.7})`;

            default:
              return null;
          }
        };

        rasterLayer = new GeoRasterLayer({
          georaster,
          proj4,
          opacity,
          resolution: 128,
          pixelValuesToColorFn: getColor,
        });

        rasterLayer.addTo(map);

        console.log(`${layerType} raster loaded`, georaster);
      } catch (error) {
        if (!cancelled) {
          console.error("AI raster loading error:", error);
        }
      }
    };

    loadRaster();

    return () => {
      cancelled = true;

      if (rasterLayer && map.hasLayer(rasterLayer)) {
        map.removeLayer(rasterLayer);
      }
    };
  }, [map, url, visible, opacity, layerType]);

  return null;
}
