import os
import xarray as xr
import geopandas as gpd
import pandas as pd
import rioxarray
from tqdm import tqdm
import matplotlib.pyplot as plt

# Paths
nc_file = "europe_precip/chirps-v2.0.2024.days_p05.nc"
study_area_folder = "study_areas"
output_folder = "europe_precip/precip_results"
os.makedirs(output_folder, exist_ok=True)

# List of wetlands to process
#wetlands = [f.split(".")[0] for f in os.listdir(study_area_folder) if f.endswith(".shp")]
wetlands = ['Farnebofjarden']

# Open dataset (don't load into memory yet)
print(f"Opening NetCDF: {nc_file}")
ds = xr.open_dataset(nc_file, decode_times=False)

precip = ds["precip"]

# Assign CRS once (don't reproject the full cube)
precip.rio.write_crs("EPSG:4326", inplace=True)

print('Opened dataset and assigned CRS.')

# Initialize results list
results = []

# Convert time values from 'days since 1980-01-01'
time_units = precip["time"].attrs["units"]  # Get the time units (e.g., 'days since 1980-01-01')
origin = pd.to_datetime(time_units.split("since")[1].strip())  # Extract the origin date
time_values = pd.to_datetime(precip["time"].values, unit="D", origin=origin)

# Loop through each time step (one day at a time)
for timestamp in tqdm(time_values, desc="Processing daily precipitation"):
    # Convert the timestamp to the correct datetime format if necessary
    timestamp_dt = (timestamp - origin).days  # Convert to number of days since origin

    # Select the precipitation for that specific timestamp
    precip_day = precip.sel(time=timestamp_dt)

    # Reproject the 2D slice
    precip_day_proj = precip_day.rio.reproject("EPSG:3035")

    # Loop through wetlands
    for wetland in wetlands:
        shapefile_path = os.path.join(study_area_folder, f"{wetland}.shp")
        shape = gpd.read_file(shapefile_path).to_crs("EPSG:3035")

        try:
            clipped = precip_day_proj.rio.clip(shape.geometry, shape.crs, all_touched=True)

            print(clipped)

            # plot the clipped data
            clipped.plot()
            plt.show()

            mean_val = float(clipped.mean(skipna=True).values)

            print(f"Processed {wetland} on {timestamp}: {mean_val}")

            results.append({
                "time": pd.to_datetime(str(timestamp)),
                "wetland_name": wetland,
                "precip_mean": mean_val
            })
        except Exception as e:
            print(f"⚠️ Failed to process {wetland} on {timestamp}: {e}")

# Create DataFrame from all results
all_results = pd.DataFrame(results)

# Pivot to get daily precip for each wetland as a column
final_df = all_results.pivot_table(
    index="time", columns="wetland_name", values="precip_mean", aggfunc="mean"
)

# Save to CSV
final_df.to_csv(os.path.join(output_folder, "aggregated_precipitation_chirps.csv"))
print("✅ Precipitation extraction complete!")
