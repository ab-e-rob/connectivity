import rasterio
import numpy as np
import cv2
from scipy.ndimage import uniform_filter
import matplotlib.pyplot as plt
from scipy import stats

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

file = 'sar_imagery/Farnebofjarden_sar/S1A_IW_GRDH_1SDV_20240614T052323_20240614T052348_054315_069B7A_6898.tif'
landcover_path = "landcover/10m_corine_clipped.tif"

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
    ndpi_image = np.clip(ndpi_image, 0, 10)

    # plot histogram of values

    plt.hist(ndpi_image.flatten(), bins=500, range=(0, 10), log=True)
    plt.title('Histogram of NDPI values (Log Scale)')
    plt.xlabel('NDPI Value')
    plt.ylabel('Log Frequency')
    plt.show()

    # Flatten and remove zero values
    nonzero_values = ndpi_image[ndpi_image > 0].flatten()

    # Compute mean and standard deviation
    mean_val = np.mean(nonzero_values)
    std_val = np.std(nonzero_values)

    # Choose a threshold (mean + 2*std)
    threshold = mean_val + 3 * std_val

    print(f"Mean: {mean_val:.4f}, Standard Deviation: {std_val:.4f}")
    print(f"Threshold (Mean + 2σ): {threshold:.4f}")

    # Plot histogram with threshold
    plt.hist(nonzero_values, bins=500, range=(0, 5), log=True)
    plt.axvline(threshold, color='r', linestyle='dashed', linewidth=2, label=f"Mean + 2σ: {threshold:.2f}")
    plt.legend()
    plt.title('Log-Scaled Histogram with Mean + 2σ Threshold')
    plt.xlabel('NDPI Value')
    plt.ylabel('Log Frequency')
    plt.show()

    # Apply threshold to create a binary mask
    binary_mask = (ndpi_image > threshold).astype(np.uint8)

    # Save
    output_path = 'ndpi_stats/ndpi_thresholded_test.tif'
    with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=binary_mask.shape[0],
            width=binary_mask.shape[1],
            count=1,
            dtype=rasterio.uint8,
            crs=src.crs,
            transform=src.transform) as dst:
        dst.write(binary_mask, 1)