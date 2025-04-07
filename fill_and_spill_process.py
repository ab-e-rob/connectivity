import rasterio
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
from skimage.measure import label, regionprops
from rasterio.mask import mask
import geopandas as gpd
from shapely.geometry import Point, mapping
from rasterio.warp import reproject, calculate_default_transform
from rasterio.transform import xy
import os

# ---- Setup ---- #
aoi = 'Farnebofjarden'
aoi_shapefile = gpd.read_file('study_areas/Farnebofjarden.shp')
output_dir = f'fill_and_spill_results/{aoi}'
os.makedirs(output_dir, exist_ok=True)

# ---- Preprocess DEM ---- #
# Load and reproject DEM
with rasterio.open(f'dem/{aoi}_COP_30.tif') as src:
    transform, width, height = calculate_default_transform(
        src.crs, 'EPSG:3035', src.width, src.height, *src.bounds
    )

    profile = src.profile.copy()
    profile.update(crs='EPSG:3035', transform=transform, width=width, height=height)

    reprojected_dem = np.zeros((height, width), dtype=np.float32)

    reproject(
        source=rasterio.band(src, 1),
        destination=reprojected_dem,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=transform,
        dst_crs='EPSG:3035',
        resampling=rasterio.enums.Resampling.nearest
    )

    reprojected_dem_path = f'dem/{aoi}_reprojected.tif'
    with rasterio.open(reprojected_dem_path, 'w', **profile) as dst:
        dst.write(reprojected_dem, 1)

# Reproject AOI shapefile to match DEM
aoi_shapefile = aoi_shapefile.to_crs(profile['crs'])

# ---- Clip DEM to AOI ---- #
with rasterio.open(reprojected_dem_path) as src:
    geoms = [mapping(geom) for geom in aoi_shapefile.geometry]
    out_image, out_transform = mask(src, geoms, crop=True)
    out_meta = src.meta.copy()
    out_meta.update({
        "height": out_image.shape[1],
        "width": out_image.shape[2],
        "transform": out_transform
    })

clipped_dem = out_image[0]

# ---- Delineate Depressions ---- #
local_minima = ndimage.minimum_filter(clipped_dem, size=3)
depressions = clipped_dem == local_minima
print("Depressions detected in DEM.")
print(f"Number of depressions: {np.sum(depressions)}")

# ---- Identify Spill Points ---- #
labeled_depressions = label(depressions)
spill_points = []

print("Finding spill points...")
for region in regionprops(labeled_depressions):
    if region.area > 100:
        min_idx = np.argmin(clipped_dem[region.coords[:, 0], region.coords[:, 1]])
        row, col = region.coords[min_idx]
        spill_points.append((row, col))

print(f"Number of spill points detected: {len(spill_points)}")

spill_elevations = [clipped_dem[row, col] for row, col in spill_points]
print(f"Spill point elevations: min={min(spill_elevations)}, max={max(spill_elevations)}, range={max(spill_elevations) - min(spill_elevations)}")

# ---- Calculate Storage Capacity ---- #
def compute_storage_capacity(dem, spill_point, max_depth=5):
    row, col = spill_point
    water_depth = dem - dem[row, col]
    water_depth[water_depth < 0] = 0
    return water_depth

print("Computing storage capacity...")
storage_capacity_raster = np.zeros_like(clipped_dem, dtype=float)
for spill_point in spill_points:
    storage_capacity_raster += compute_storage_capacity(clipped_dem, spill_point)

# ---- Save Spill Points ---- #
spill_coords = [xy(out_transform, row, col) for row, col in spill_points]
spill_geoms = [Point(x, y) for x, y in spill_coords]
gdf_spill_points = gpd.GeoDataFrame(geometry=spill_geoms, crs=profile['crs'])
gdf_spill_points.to_file(f'{output_dir}/spill_points.shp')

# ---- Save Storage Capacity Raster ---- #
storage_profile = profile.copy()
storage_profile.update({
    "height": storage_capacity_raster.shape[0],
    "width": storage_capacity_raster.shape[1],
    "transform": out_transform
})

with rasterio.open(f'{output_dir}/storage_capacity.tif', 'w', **storage_profile) as dst:
    dst.write(storage_capacity_raster, 1)

# ---- Plot Results ---- #
plt.imshow(clipped_dem, cmap='terrain')
for row, col in spill_points:
    plt.scatter(col, row, c='r', s=50, label='Spill Point')
plt.title("Clipped DEM with Spill Points")
plt.show()

plt.imshow(storage_capacity_raster, cmap='Blues')
plt.title("Storage Capacity")
plt.colorbar()
plt.show()
