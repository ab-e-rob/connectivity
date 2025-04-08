import os
import xarray as xr
import geopandas as gpd
import pandas as pd
import rioxarray
from tqdm import tqdm
import matplotlib.pyplot as plt

# Paths
nc_file = "europe_precip/rr_ens_mean_0.1deg_reg_2011-2024_v31.0e.nc"
study_area_folder = "study_areas"
output_folder = "europe_precip/precip_results"
os.makedirs(output_folder, exist_ok=True)

# List of wetlands to process
#wetlands = [f.split(".")[0] for f in os.listdir(study_area_folder) if f.endswith(".shp")]
wetlands = ['Farnebofjarden']

# Open dataset (don't load into memory yet)
print(f"Opening NetCDF: {nc_file}")
ds = xr.open_dataset(nc_file, decode_times=True)

# Get precip
precip = ds["rr"]

# Assign CRS once (don't reproject the full cube)
precip.rio.write_crs("EPSG:4326", inplace=True)

print('Opened dataset and assigned CRS.')

# Initialize results list
results = []

time_values = pd.to_datetime(ds["time"].values)

time_values = time_values[(time_values >= "2024-01-01") & (time_values <= "2024-12-31")]

# Loop through each time step (one day at a time)
for timestamp in tqdm(time_values, desc="Processing daily precipitation"):
    # Convert timestamp to number of days since 2024-01-01 (integer)
    day_number = (timestamp - pd.Timestamp('2024-01-01')).days

    try:
        # Select the precipitation data for the corresponding valid_time (day_number)
        precip_day = precip.sel(time=timestamp)

        # Mask out values that are zero or missing
        precip_day_masked = precip_day.where(precip_day > 0, drop=True)

        # If there are valid precipitation values for this day
        if precip_day_masked.count().values > 0:
            # Reproject the 2D slice
            precip_day_proj = precip_day_masked.rio.reproject("EPSG:3035")

            # Loop through wetlands
            for wetland in wetlands:
                shapefile_path = os.path.join(study_area_folder, f"{wetland}.shp")
                shape = gpd.read_file(shapefile_path).to_crs("EPSG:3035")

                try:
                    # Clip the precipitation data to the wetland area
                    clipped = precip_day_proj.rio.clip(shape.geometry, shape.crs, all_touched=True)

                    # Mask out missing values (NaN)
                    clipped = clipped.dropna(dim='y', how='all').dropna(dim='x', how='all')

                    # Calculate the sum of the valid precipitation values
                    precip_sum = clipped.sum(skipna=True).values  # sum of all non-NaN precipitation values

                    print(f"Processed {wetland} on {timestamp}: Total Precip = {precip_sum} mm")

                    results.append({
                        "time": timestamp,
                        "wetland_name": wetland,
                        "precip_sum": precip_sum  # Store the sum of precipitation
                    })
                except Exception as e:
                    print(f"⚠️ Failed to process {wetland} on {timestamp}: {e}")
        else:
            # If no valid precipitation values, set sum to 0
            print(f"No valid precipitation data for {timestamp}. Setting sum to 0.")
            for wetland in wetlands:
                results.append({
                    "time": timestamp,
                    "wetland_name": wetland,
                    "precip_sum": 0.0  # Store sum as 0
                })

    except Exception as e:
        print(f"⚠️ Failed to process precipitation for {timestamp}: {e}")

# Create DataFrame from all results
all_results = pd.DataFrame(results)

# Pivot to get daily precip for each wetland as a column
final_df = all_results.pivot_table(
    index="time", columns="wetland_name", values="precip_sum", aggfunc="mean"
)

# Save to CSV
final_df.to_csv(os.path.join(output_folder, "aggregated_precipitation_eobs.csv"))
print("✅ Precipitation extraction complete!")
