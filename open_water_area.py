import os
import csv
import rasterio
import geopandas as gpd
import pandas as pd
from shapely.geometry import shape, MultiPolygon
from rasterio import features
import matplotlib.pyplot as plt

### calculates the water extent area for open water only, as to compare with the wetland_water area

wetland_name = 'Tjalmejaure'
year = 2024

TIFF_FILE_DIR = f'ndpi/results/{wetland_name}/open_water_masks'
PREDICTION_CSV_FILE = f'waterextent_data/open_water_only/{wetland_name}_extent_open.csv'
WETLAND_BOUNDARY_SHAPEFILE = f'study_areas/{wetland_name}.shp'

def process_tiffs():
    """ Convert binary TIFF files to shapefiles and calculate area in square meters. """
    utm_crs = "EPSG:3035"  # Ensure CRS is in meters
    areas = []

    for filename in os.listdir(TIFF_FILE_DIR):
        if filename.endswith(".tif"):
            raster_path = os.path.join(TIFF_FILE_DIR, filename)
            image_date = pd.to_datetime(filename[17:25], format='%Y%m%d', errors='coerce')

            # process only from year 2024
            if image_date.year != year:
                continue

            with rasterio.open(raster_path) as src:
                binary_array = src.read(1)
                transform = src.transform

                # Extract water mask as polygons
                shapes = list(features.shapes(binary_array, transform=transform))

                polygons = [shape(geom) for geom, value in shapes if value == 1]

                # Skip if there are no polygons
                if not polygons:
                    continue

                dissolved_polygon = MultiPolygon(polygons).buffer(0)

                wetland_boundary = gpd.read_file(WETLAND_BOUNDARY_SHAPEFILE)
                wetland_boundary = wetland_boundary.to_crs(utm_crs)


                dissolved_gdf = gpd.GeoDataFrame(geometry=[dissolved_polygon], crs=src.crs)
                # project to UTM
                dissolved_gdf = dissolved_gdf.to_crs(utm_crs)

                dissolved_gdf = gpd.clip(dissolved_gdf, wetland_boundary)

                # Skip if there are no polygons after clipping
                if dissolved_gdf.empty:
                    continue

                print('Calculating area for:', filename)

                # Convert to UTM for area calculation
                dissolved_gdf = dissolved_gdf.to_crs(utm_crs)

                area_utm = dissolved_gdf.geometry.area.iloc[0]  # Calculate area in m²

                # Store area result
                areas.append({'Name': wetland_name, 'Date': image_date, 'Area (metres squared)': area_utm})

    # Save areas to CSV
    with open(PREDICTION_CSV_FILE, 'w', newline='') as csvfile:
        fieldnames = ['Name', 'Date', 'Area (metres squared)']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(areas)


# Run the function
process_tiffs()
