import os
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from rasterio.mask import mask
import geopandas as gpd
import fiona
from shapely.geometry import shape, mapping

wetland_name = 'Lough_erne'
year = str(2024)

# Define the directories
water_mask_dir = f'ndpi/results/{wetland_name}/open_water_masks'
flooded_veg_mask_dir = f'ndpi/results/{wetland_name}/flooded_vegetation_masks'
output_dir = f'ndpi/results/{wetland_name}/wetland_water_masks'

wetland_boundary = f'study_areas/{wetland_name}.shp'

# Read the wetland boundary using Fiona
with fiona.open(wetland_boundary, 'r') as shapefile:
    # Extract the geometry from the shapefile
    wetland_geometry = [shape(feature['geometry']) for feature in shapefile]

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

# Get the list of files in both directories
water_mask_files = sorted([f for f in os.listdir(water_mask_dir) if f.endswith('.tif') and year in f])
flooded_veg_mask_files = sorted([f for f in os.listdir(flooded_veg_mask_dir) if f.endswith('.tif') and year in f])

# Create dictionaries to match files by the first part of the filename (e.g., the first 48 characters)
water_mask_dict = {os.path.splitext(f)[0][:48]: f for f in water_mask_files}
flooded_veg_mask_dict = {os.path.splitext(f)[0][:48]: f for f in flooded_veg_mask_files}

# Pair files based on matching filenames (first 48 characters)
for key, water_file in water_mask_dict.items():
    if key in flooded_veg_mask_dict:
        veg_file = flooded_veg_mask_dict[key]

        water_mask_path = os.path.join(water_mask_dir, water_file)
        veg_mask_path = os.path.join(flooded_veg_mask_dir, veg_file)

        # # Read the water mask and flooded vegetation mask
        # Read the water mask and flooded vegetation mask
        with rasterio.open(water_mask_path) as water_src, rasterio.open(veg_mask_path) as veg_src:
            water_mask = water_src.read(1)  # Read the first band (assuming single band)
            veg_mask = veg_src.read(1)  # Read the first band (assuming single band)

            # Combine the two masks (1 if either is water or flooded vegetation)
            combined_mask = np.where((water_mask == 1) | (veg_mask == 1), 1, 0)

            # Clip the combined mask using the wetland boundary geometry
            # Convert the wetland geometry list to a GeoDataFrame
            wetland_gdf = gpd.GeoDataFrame(geometry=wetland_geometry)

            # Reproject to match the CRS of the raster if necessary
            if water_src.crs != wetland_gdf.crs:
                wetland_gdf = wetland_gdf.set_crs(water_src.crs, allow_override=True)

            # Create a mask using the wetland geometry (this will be a boolean mask)
            geometry_mask = rasterio.features.geometry_mask(wetland_gdf.geometry, transform=water_src.transform,
                                                            invert=True,
                                                            out_shape=(water_src.height, water_src.width))

            # Apply the geometry mask to the combined mask
            combined_mask_cropped = np.where(geometry_mask, combined_mask, 0)

            # Ensure the result is 2D (height x width)
            combined_mask_cropped = combined_mask_cropped.reshape(water_src.height, water_src.width)

            # Update the profile with the new shape and transformation
            profile = water_src.profile
            profile.update({
                'transform': water_src.transform,
                'height': combined_mask_cropped.shape[0],
                'width': combined_mask_cropped.shape[1],
                'count': 1,
                'dtype': 'float32',  # Make sure it's float32
            })

            # Ensure the new combined mask is applied to the clipped raster
            output_filename = os.path.splitext(water_file[:55])[0] + "_combined_mask.tif"
            output_file_path = os.path.join(output_dir, output_filename)

            with rasterio.open(output_file_path, 'w', **profile) as dst:
                dst.write(combined_mask_cropped.astype(rasterio.float32), 1)

            print(f"Clipped mask saved at: {output_file_path}")
    else:
        print(f"Warning: No matching pair found for {water_file[:48]}")

print("All matching masks have been processed.")
