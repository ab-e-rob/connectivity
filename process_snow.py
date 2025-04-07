import os
import xarray as xr
import numpy as np
import geopandas as gpd
import rioxarray
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import rasterio

# Paths
nc_folder = "snow_raster"
sar_folder = "ndpi/results"
study_area_folder = "study_areas"
output_folder = "snow_raster/snow_results"
os.makedirs(output_folder, exist_ok=True)

# Function to process a single NetCDF file
# Function to process a single NetCDF file
def process_nc(nc_file, sar_file, shapefile, wetland_name):
    # Open NetCDF
    ds = xr.open_dataset(nc_file)
    snow = ds["sce500"]

    # Convert SCE to fraction
    snow_values = snow.where((snow > 100) & (snow < 200), np.nan) - 100

    # Ensure correct CRS (originally WGS84)
    snow_values = snow_values.rio.write_crs("EPSG:4326")

    # Reproject raster to EPSG:3035
    snow_values = snow_values.rio.reproject("EPSG:3035")

    # Load and reproject the shapefile to EPSG:3035
    shape = gpd.read_file(shapefile).to_crs("EPSG:3035")

    # Clip raster using the shapefile
    snow_values = snow_values.rio.clip(shape.geometry, shape.crs, all_touched=True)

    # Get pixel resolution (after reprojection)
    res_x, res_y = snow_values.rio.resolution()

    pixel_area = abs(res_x * res_y)  # Ensure positive area in square meters

    # Compute shapefile area in square meters
    shapefile_area = shape.area.sum()

    # Filter out pixels with snow values ≤ 0
    valid_snow_pixels = np.count_nonzero(snow_values.values > 0)

    # Compute snow-covered area
    snow_covered_area = valid_snow_pixels * pixel_area

    # Compute snow fraction
    snow_fraction = snow_covered_area / shapefile_area if shapefile_area > 0 else np.nan

    # Plot snow values only when there are unique values
    # if len(np.unique(snow_values.values[~np.isnan(snow_values.values)])) > 1:
    #     snow_values.plot()
    #     plt.show()

    # Save results
    result = pd.DataFrame({
        "wetland": [wetland_name],
        "date": [ds.time.values[0]],
        "snow_fraction": [snow_fraction]
    })

    print(result)
    result.to_csv(f"{output_folder}/snow_{wetland_name}.csv", mode='a', header=not os.path.exists(f"{output_folder}/snow_{wetland_name}.csv"), index=False)


# Loop through SAR images & find matching NC files
for wetland_name in os.listdir(sar_folder):
    wetland_path = os.path.join(sar_folder, wetland_name, "wetland_water_masks")
    shapefile = os.path.join(study_area_folder, f"{wetland_name}.shp")

    for sar_file in os.listdir(wetland_path):
        if sar_file.endswith(".tif"):
            sar_date = sar_file.split("_")[4][:8]  # Extract YYYYMMDD
            nc_file = os.path.join(nc_folder, f"c_gls_SCE500_{sar_date}0000_CEURO_MODIS_V1.0.1.nc")

            if os.path.exists(nc_file):
                print(f"Processing {nc_file} for {wetland_name}...")
                process_nc(nc_file, sar_file, shapefile, wetland_name)
            else:
                print(f"No matching NC file for {sar_date}")
