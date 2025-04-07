import numpy as np
import rasterio
import os
from skimage.util import view_as_blocks
from skimage.filters import threshold_otsu
import cv2
from scipy.ndimage import uniform_filter
from skimage.morphology import disk, opening
import rasterio.mask
from matplotlib import pyplot as plt

year = 2024
wetland_name = 'Shatsk'

# Directories
input_dir = f"sar_imagery/{wetland_name}_sar"
output_dir = f"ndpi/results/{wetland_name}/flooded_vegetation_masks"
mask_output_path = f"ndpi/results/inundation_potential_{wetland_name}_{year}.tif"
output_variance_map_path = f"ndpi/results/variance_map_{wetland_name}_{year}.tif"

os.makedirs(output_dir, exist_ok=True)


def refined_lee_filter(img, size=9):
    """Apply the refined Lee filter to reduce speckle noise in SAR imagery."""
    img = np.nan_to_num(img, nan=0)

    mean_kernel = uniform_filter(img, size)
    mean_of_squared = uniform_filter(img ** 2, size)
    variance_kernel = np.maximum(mean_of_squared - mean_kernel ** 2, 0)

    # Coefficient of variation
    ci = np.sqrt(variance_kernel) / (mean_kernel + 1e-8)
    cu = 0.523  # Theoretical value for speckle noise
    cmax = 1.73  # Maximum value for fully developed speckle

    # Compute weight
    weights = np.where(ci < cu, 0, np.where(ci > cmax, 1, (ci - cu) / (cmax - cu)))

    return mean_kernel + weights * (img - mean_kernel)


def load_landcover_mask(landcover_path, reference_path, valid_classes):
    """Loads and aligns a land cover mask to match a reference raster."""
    with rasterio.open(reference_path) as ref:
        ref_bounds = ref.bounds
        ref_transform = ref.transform
        ref_crs = ref.crs
        ref_shape = (ref.height, ref.width)

    with rasterio.open(landcover_path) as src:
        if src.crs != ref_crs:
            print("Reprojecting landcover raster to match reference CRS...")
            from rasterio.warp import reproject, Resampling
            landcover_data = np.zeros((ref_shape[0], ref_shape[1]), dtype=np.uint8)
            reproject(
                source=rasterio.band(src, 1),
                destination=landcover_data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref_transform,
                dst_crs=ref_crs,
                resampling=Resampling.nearest
            )
        else:
            landcover_data = src.read(1, window=rasterio.windows.from_bounds(*ref_bounds, transform=src.transform))

    if landcover_data.shape != ref_shape:
        print(f"Resizing landcover data from {landcover_data.shape} to {ref_shape}...")
        landcover_data = cv2.resize(landcover_data, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_NEAREST)

    landcover_mask = np.isin(landcover_data, valid_classes).astype(np.uint8)
    return landcover_mask


def adaptive_otsu(image, percentile=50):
    """Apply Otsu’s method only on the lower percentile of pixel values."""
    cutoff_value = np.percentile(image, percentile)
    masked_image = np.where(image <= cutoff_value, image, np.nan)
    valid_pixels = masked_image[~np.isnan(masked_image)]

    if valid_pixels.size > 0:
        threshold = threshold_otsu(valid_pixels)
        return (image < threshold).astype(np.uint8)

    return np.zeros_like(image, dtype=np.uint8)


def main_flooded_vegetation(input_dir, output_dir, mask_output_path, output_variance_map_path, landcover_path,
                            selected_year):
    """Main function to process SAR images, compute NDPI, and generate inundation masks."""

    input_files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if
                   f.endswith('.tif') and str(selected_year) in f]

    if not input_files:
        print(f"No images found for the year {selected_year} in {input_dir}")
        return

    print(f"Processing {len(input_files)} SAR images for {selected_year}...")

    for file in input_files:
        with rasterio.open(file) as src:
            vv_band, vh_band = src.read(1).astype(float), src.read(2).astype(float)

            # nan to num for the bands
            vv_band = np.nan_to_num(vv_band, nan=0)
            vh_band = np.nan_to_num(vh_band, nan=0)

            # Apply refined Lee filter
            vv_band, vh_band = refined_lee_filter(vv_band, size=7), refined_lee_filter(vh_band, size=7)

            # Compute NDPI
            #ndpi_image = (vv_band - vh_band) / (np.abs(vv_band) + np.abs(vh_band) + 1e-8)
            ndpi_image = (vh_band / (vv_band + 1e-8))

            # Apply landcover mask
            landcover_mask = load_landcover_mask(landcover_path, file, valid_classes=[50])
            ndpi_image = ndpi_image * (landcover_mask == 0)

            # Clip values to [-1, 1]
            ndpi_image = np.clip(ndpi_image, 0, 5)

            # normalise values to -1 to 1
            #ndpi_image = (ndpi_image - np.min(ndpi_image)) / (np.max(ndpi_image) - np.min(ndpi_image)) * 2 - 1

            # show the image
            plt.imshow(ndpi_image, cmap='RdBu')
            plt.colorbar()
            plt.title(f"NDPI: {file}", fontsize=6)
            plt.show()


            # Apply adaptive Otsu thresholding
            thresholded_ndpi = (ndpi_image > 2.5).astype(np.uint8)
            #smoothed_mask = adaptive_otsu(ndpi_image, percentile=50)

            # Smooth the mask
            #smoothed_mask = cv2.GaussianBlur(thresholded_ndpi.astype(np.float32), (3, 3), 0)
            #smoothed_mask = (smoothed_mask > 0.5).astype(np.uint8)

            # Output file path
            output_path = os.path.join(output_dir, f"{os.path.basename(file[:-4])}_flooded_vegetation_mask.tif")

            # Save result
            with rasterio.open(output_path, "w", driver="GTiff", height=thresholded_ndpi.shape[0],
                               width=thresholded_ndpi.shape[1], count=1, dtype=rasterio.uint8,
                               crs=src.crs, transform=src.transform) as dst:
                dst.write(thresholded_ndpi, 1)

            print(f"Saved flooded vegetation mask to {output_path}")


# Create output directories
os.makedirs(output_dir, exist_ok=True)

if __name__ == "__main__":
    landcover_path = "landcover/10m_corine_clipped.tif"
    main_flooded_vegetation(input_dir, output_dir, mask_output_path, output_variance_map_path, landcover_path, year)
