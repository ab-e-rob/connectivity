import os
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt

# Define paths
aoi = "Farnebofjarden"  # Replace with your AOI
cc_shapefile_dir = f"cc_results/wetlandwater_cc/{aoi}"
pc_index_csv = f"cc_results/PC_results/{aoi}/pc_index_2024.csv"

# Initialize lists to store data
dates = []
num_connected_components = []
total_areas = []
probability_indices = []

# Process connected components shapefiles
for file in sorted(os.listdir(cc_shapefile_dir)):
    if file.endswith(".shp"):
        # Read shapefile
        shapefile_path = os.path.join(cc_shapefile_dir, file)
        gdf = gpd.read_file(shapefile_path)

        # Calculate number of connected components and total area
        num_connected_components.append(len(gdf))
        total_areas.append(gdf.geometry.area.sum())

# Read probability index CSV
pc_df = pd.read_csv(pc_index_csv)
print(pc_df.head())
pc_df = pc_df.sort_values("date")

# Match probability indices with dates
probability_indices = pc_df["p_index"].tolist()

# Plot the data
fig, ax1 = plt.subplots(figsize=(10, 6))

# Plot number of connected components
ax1.set_xlabel("Date")
ax1.set_ylabel("Number of Connected Components", color="tab:blue")
ax1.plot(dates, num_connected_components, label="Connected Components", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")

# Plot total area
ax2 = ax1.twinx()
ax2.set_ylabel("Total Area", color="tab:green")
ax2.plot(dates, total_areas, label="Total Area", color="tab:green")
ax2.tick_params(axis="y", labelcolor="tab:green")

# Plot probability index
ax3 = ax1.twinx()
ax3.spines["right"].set_position(("outward", 60))
ax3.set_ylabel("Probability Index", color="tab:red")
ax3.plot(dates, probability_indices, label="Probability Index", color="tab:red")
ax3.tick_params(axis="y", labelcolor="tab:red")

# Format x-axis
plt.xticks(rotation=45)
plt.title(f"Connected Components, Total Area, and Probability Index for {aoi}")
fig.tight_layout()

# Show plot
plt.show()