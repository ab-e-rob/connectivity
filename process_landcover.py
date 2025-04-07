import rasterio
import glob
import numpy as np
from rasterio.merge import merge
from rasterio.mask import mask
from shapely.geometry import box
import fiona
import json

# Define input folder and output paths
input_folder = r"C:\Users\abro3569\Downloads\ESA_WorldCover_10m_2021_v200_60deg_macrotile_N30W060"
mosaic_tif = "mosaic.tif"
clipped_tif = "europe_10m_corine_landcover.tif"

# Get all TIFF file paths
tif_files = glob.glob(f"{input_folder}/*.tif")

# Initialize the list of opened raster files
src_files = [rasterio.open(tif_file) for tif_file in tif_files]

# Start the merging process by merging the first two files
mosaic, out_transform = merge(src_files[0:2])

# Continue merging the rest of the files incrementally
for tif_file in tif_files[2:]:
    with rasterio.open(tif_file) as src:
        # Merge with the current mosaic
        mosaic, out_transform = merge([src], mosaic, method='first')

# Update metadata and save the mosaicked raster
out_meta = src_files[0].meta.copy()
out_meta.update({
    "driver": "GTiff",
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": out_transform,
    "compress": "lzw",
})

# Save the mosaicked raster
with rasterio.open(mosaic_tif, "w", **out_meta) as dest:
    dest.write(mosaic)

print(f"✅ Mosaic saved as: {mosaic_tif}")

# --- CLIPPING --- #
# Define the bounding box (xmin, ymin, xmax, ymax)
bbox = [-7.632520305367734, 43.46018578494608, 30.964078568571153, 68.61873985216249]
geometry = [json.loads(box(*bbox).to_json())]  # Convert to GeoJSON format

# Open the mosaicked raster and clip it
with rasterio.open(mosaic_tif) as src:
    clipped, clipped_transform = mask(src, geometry, crop=True)
    clipped_meta = src.meta.copy()
    clipped_meta.update({
        "height": clipped.shape[1],
        "width": clipped.shape[2],
        "transform": clipped_transform
    })

# Save the clipped raster
with rasterio.open(clipped_tif, "w", **clipped_meta) as dest:
    dest.write(clipped)

print(f"✅ Clipped raster saved as: {clipped_tif}")
