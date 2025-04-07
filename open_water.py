import numpy as np
import rasterio
from skimage.filters import threshold_otsu
from scipy.ndimage import uniform_filter
import os
import glob
import cv2
from skimage.morphology import disk, opening
from sklearn.mixture import GaussianMixture
from matplotlib import pyplot as plt

wetland_name = 'Shatsk'

year = 2024

def load_landcover_mask(landcover_path, reference_path, valid_classes):
    with rasterio.open(reference_path) as ref:
        ref_bounds = ref.bounds
        ref_transform = ref.transform
        ref_crs = ref.crs
        ref_shape = (ref.height, ref.width)

    with rasterio.open(landcover_path) as src:
        if src.crs != ref_crs:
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
        landcover_data = cv2.resize(landcover_data, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_NEAREST)

    landcover_mask = np.isin(landcover_data, valid_classes).astype(np.uint8)
    return landcover_mask


def mask_open_water(open_water_mask, landcover_mask):
    """
    Mask out areas in the open water mask that correspond to built-up land classes and farmland in the landcover mask.
    """
    return open_water_mask * (landcover_mask == 0)

def refined_lee_filter(img, size=9):
    """
    Apply the refined Lee filter to reduce speckle noise in SAR imagery.
    """
    # nan to num
    img = np.nan_to_num(img, nan=0)

    mean_kernel = uniform_filter(img, size)
    mean_of_squared = uniform_filter(img**2, size)
    variance_kernel = np.maximum(mean_of_squared - mean_kernel ** 2, 0)

    # Coefficient of variation
    ci = np.sqrt(variance_kernel) / (mean_kernel + 1e-8)
    cu = 0.523  # Theoretical value for speckle noise
    cmax = 1.73  # Maximum value for fully developed speckle

    # Compute weight
    weights = np.where(ci < cu, 0, np.where(ci > cmax, 1, (ci - cu) / (cmax - cu)))

    return mean_kernel + weights * (img - mean_kernel)


def apply_gmm_threshold(image, n_components=2):
    """
    Fit a Gaussian Mixture Model and select the darkest cluster.
    """
    original_shape = image.shape  # Save original shape
    image = np.nan_to_num(image, nan=0).flatten().reshape(-1, 1)  # Flatten for GMM

    gmm = GaussianMixture(n_components=n_components, random_state=0)
    labels = gmm.fit_predict(image)

    dark_cluster = np.argmin(gmm.means_)  # Identify the darkest cluster

    return (labels.reshape(original_shape) == dark_cluster).astype(np.uint8)  # Restore original shape

def adaptive_otsu(image, percentile=50):
    """
    Apply Otsu’s method only on the lower percentile of pixel values.
    """
    cutoff_value = np.percentile(image, percentile)  # Find percentile threshold

    # Mask out bright pixels
    masked_image = np.where(image <= cutoff_value, image, np.nan)

    # Apply Otsu’s threshold to the remaining pixels (ignoring NaNs)
    valid_pixels = masked_image[~np.isnan(masked_image)]  # Get only valid pixels
    if len(valid_pixels) > 0:
        threshold = threshold_otsu(valid_pixels)
    else:
        return np.zeros_like(image, dtype=np.uint8)  # No valid pixels, return empty mask

    return (image < threshold).astype(np.uint8)  # Apply threshold to original 2D image

def create_open_water_mask_with_otsu(sar_vv_image, sar_vh_image):
    """
    Generate an open water mask using a speckle filter followed by Otsu's thresholding.
    This version takes both VV and VH bands and averages them.
    """

    # Average the VV and VH bands

    sar_image = -(sar_vv_image * sar_vh_image)

    # Apply the refined Lee filter
    sar_image = refined_lee_filter(sar_image, size=3)

    # apply 3x3 gaussian smoothing filter
    #sar_image = cv2.GaussianBlur(sar_image.astype(np.float32), (3, 3), 0)

    open_water_mask = adaptive_otsu(sar_image, percentile=100)

    return open_water_mask


def process_sar_images_with_otsu(sar_dir, output_dir, landcover_path):
    """
    Process SAR images to generate open water masks using a speckle filter and Otsu's method.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    sar_files = glob.glob(os.path.join(sar_dir, "*.tif"))

    sar_files = [f for f in sar_files if year in os.path.basename(f)]

    for sar_file in sar_files:
        with rasterio.open(sar_file) as src:
            # Read VV and VH bands
            vv_band = src.read(1)
            vh_band = src.read(2)

            # Create open water mask using the average of VV and VH bands
            open_water_mask = create_open_water_mask_with_otsu(vv_band, vh_band)

            # Load landcover mask and apply it before smoothing
            landcover_mask = load_landcover_mask(landcover_path, sar_file, valid_classes=[])

            # Apply landcover mask before smoothing
            open_water_mask = mask_open_water(open_water_mask, landcover_mask)

            # Morphological opening to remove small noise
            open_water_mask = opening(open_water_mask, disk(2))

            # Apply Gaussian filter for smooth transitions
            #smoothed_mask = cv2.GaussianBlur(open_water_mask.astype(np.float32), (3, 3), 0)


            output_path = os.path.join(output_dir, f"{os.path.basename(sar_file)}_open_water_mask.tif")
            with rasterio.open(
                    output_path,
                    "w",
                    driver="GTiff",
                    height=open_water_mask.shape[0],
                    width=open_water_mask.shape[1],
                    count=1,
                    dtype=rasterio.uint8,
                    crs=src.crs,
                    transform=src.transform,
            ) as dst:
                dst.write(open_water_mask.astype(rasterio.uint8), 1)
            print(f"Saved open water mask to {output_path}")

# Directory containing SAR images
sar_directory = f"sar_imagery/{wetland_name}_sar/"

# Directory to save the open water masks
output_directory = f"ndpi/results/{wetland_name}/open_water_masks"

# Landcover path
landcover_path = "landcover/10m_corine_clipped.tif"

# Call the function
process_sar_images_with_otsu(sar_directory, output_directory, landcover_path)
