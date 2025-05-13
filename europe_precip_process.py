import os
import xarray as xr
import geopandas as gpd
import pandas as pd
import rioxarray
from tqdm import tqdm
import matplotlib.pyplot as plt

# Paths
nc_file = "europe_precip/rr_ens_mean_0.1deg_reg_2011-2024_v31.0e.nc"
input_shapefile_path = "europe_precip/watersheds.shp"
output_folder = "europe_precip/precip_results"
os.makedirs(output_folder, exist_ok=True)

# Load shapefile and reproject to match dataset CRS
gdf = gpd.read_file(input_shapefile_path).to_crs("EPSG:4326")

# Dissolve by MERGE_SRC so each group becomes one geometry
dissolved = gdf.dissolve(by="MERGE_SRC").reset_index()

# Open NetCDF
print(f"Opening NetCDF: {nc_file}")
ds = xr.open_dataset(nc_file, decode_times=True)
precip = ds["rr"]
precip.rio.write_crs("EPSG:4326", inplace=True)
print('Opened dataset and assigned CRS.')

# Filter time to 2024 only
time_values = pd.to_datetime(ds["time"].values)
time_values = time_values[(time_values >= "2024-01-01") & (time_values <= "2024-12-31")]

# Initialize results list
results = []

# Loop over wetlands
for _, row in tqdm(dissolved.iterrows(), total=dissolved.shape[0], desc="Processing wetlands"):
    wetland_name = row["MERGE_SRC"]
    geom = gpd.GeoSeries([row.geometry], crs="EPSG:4326").to_crs("EPSG:3035")

    # # test plot shapefile to make sure it is watersheds and wetland
    # fig, ax = plt.subplots()
    # geom.boundary.plot(ax=ax, color='red')
    # plt.show()

    # Loop over time
    for timestamp in time_values:
        try:
            precip_day = precip.sel(time=timestamp)
            precip_day_masked = precip_day.where(precip_day > 0, drop=True)

            if precip_day_masked.count().values > 0:
                precip_day_proj = precip_day_masked.rio.reproject("EPSG:3035")

                # Clip
                clipped = precip_day_proj.rio.clip(geom.geometry, geom.crs, all_touched=True)
                clipped = clipped.dropna(dim='y', how='all').dropna(dim='x', how='all')

                precip_sum = clipped.sum(skipna=True).values.item()
                print(f"Processed {wetland_name} on {timestamp.date()}: Total Precip = {precip_sum:.2f} mm")
            else:
                precip_sum = 0.0

        except Exception as e:
            print(f"⚠️ Error processing {wetland_name} on {timestamp.date()}: {e}")
            precip_sum = 0.0

        results.append({
            "time": timestamp,
            "wetland_name": wetland_name,
            "precip_sum": precip_sum
        })

# Create DataFrame and pivot
all_results = pd.DataFrame(results)
final_df = all_results.pivot_table(index="time", columns="wetland_name", values="precip_sum", aggfunc="mean")

# Save
final_df.to_csv(os.path.join(output_folder, "aggregated_precipitation_eobs.csv"))
print("✅ Precipitation extraction complete!")
