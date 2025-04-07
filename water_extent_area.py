import os
import csv
import rasterio
import geopandas as gpd
import pandas as pd
from shapely.geometry import shape, MultiPolygon
from rasterio import features
import matplotlib.pyplot as plt

wetland_name = 'Kozyansky'
year = 2024

TIFF_FILE_DIR = f'ndpi/results/{wetland_name}/wetland_water_masks'
PREDICTION_SHAPEFILES_DIR = f'ndpi/results/{wetland_name}/shapefiles'
PREDICTION_CSV_FILE = f'waterextent_data/{wetland_name}_extent.csv'
WETLAND_BOUNDARY_SHAPEFILE = f'study_areas/{wetland_name}.shp'

# Ensure output directory exists
os.makedirs(PREDICTION_SHAPEFILES_DIR, exist_ok=True)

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

                if polygons:
                    dissolved_polygon = MultiPolygon(polygons).buffer(0)

                    wetland_boundary = gpd.read_file(WETLAND_BOUNDARY_SHAPEFILE)
                    wetland_boundary = wetland_boundary.to_crs(utm_crs)


                    dissolved_gdf = gpd.GeoDataFrame(geometry=[dissolved_polygon], crs=src.crs)
                    # project to UTM
                    dissolved_gdf = dissolved_gdf.to_crs(utm_crs)
                    dissolved_gdf = gpd.clip(dissolved_gdf, wetland_boundary)

                    # Convert to UTM for area calculation
                    dissolved_gdf = dissolved_gdf.to_crs(utm_crs)
                    area_utm = dissolved_gdf.geometry.area.iloc[0]  # Calculate area in m²

                    # Save shapefile
                    output_path = os.path.join(PREDICTION_SHAPEFILES_DIR, f"{filename[:-4]}.shp")
                    dissolved_gdf.to_file(output_path)
                    print(f"Shapefile saved: {output_path}")

                    # Store area result
                    areas.append({'Name': wetland_name, 'Date': image_date, 'Area (metres squared)': area_utm})

    # Save areas to CSV
    with open(PREDICTION_CSV_FILE, 'w', newline='') as csvfile:
        fieldnames = ['Name', 'Date', 'Area (metres squared)']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(areas)

    print(f"Area calculations saved to: {PREDICTION_CSV_FILE}")

# Run the function
process_tiffs()
