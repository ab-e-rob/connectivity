import os
import numpy as np
import rasterio
from scipy.ndimage import label, center_of_mass
from scipy.spatial.distance import cdist
import re
from datetime import datetime
import csv

# Set up parameters
aois = ['Martimoaapa', 'Berezinsky', 'Koitelainen',
        'Lataseno', 'Alam', 'Tjalmejaure']

year = 2024

for aoi in aois:
    print(f"\n--- Processing AOI: {aoi} ---\n")

    input_dir = f"ndpi/results/{aoi}/wetland_water_masks"
    output_csv = f"cc_results/PC_results/{aoi}/pc_index_{year}.csv"
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    beta = 0.0001  # Adjust based on dispersal assumptions


    def calculate_pc_index(binary_raster_path, beta=0.001):

        with rasterio.open(binary_raster_path) as src:
            binary_data = src.read(1)
            transform = src.transform
            pixel_area = abs(transform[0] * transform[4])

        structure = np.ones((3, 3), dtype=int)
        labeled, num_features = label(binary_data == 1, structure=structure)

        if num_features == 0:
            return 0.0

        patch_areas = []
        centroids = []

        for i in range(1, num_features + 1):
            patch_mask = labeled == i
            area = np.sum(patch_mask) * pixel_area
            centroid = center_of_mass(patch_mask)
            y, x = centroid
            x_coord, y_coord = rasterio.transform.xy(transform, y, x, offset='center')
            patch_areas.append(area)
            centroids.append((x_coord, y_coord))

        patch_areas = np.array(patch_areas)
        centroids = np.array(centroids)
        total_area = binary_data.size * pixel_area

        distances = cdist(centroids, centroids)
        prob_matrix = np.exp(-beta * distances)
        area_outer = np.outer(patch_areas, patch_areas)
        pc_numerator = np.sum(area_outer * prob_matrix)
        pc_index = pc_numerator / (total_area ** 2)

        return pc_index


    # Filter input files by year using date pattern in filename
    input_files = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
        if f.endswith('.tif') and re.search(r'(\d{8})T', f) and
        datetime.strptime(re.search(r'(\d{8})T', f).group(1), '%Y%m%d').year == year
    ]

    # Sort for consistency
    input_files = sorted(input_files)

    # ----------------------
    # Process and save to CSV
    # ----------------------
    results = []

    print(f"--- PC Indexes for AOI: {aoi} in {year} ---\n")

    for path in input_files:
        fname = os.path.basename(path)
        date_str = re.search(r'(\d{8})T', fname).group(1)
        date = datetime.strptime(date_str, '%Y%m%d').date()
        pc = calculate_pc_index(path, beta)
        results.append((fname, date, pc))
        print(f"{fname}: Date = {date}, PC = {pc:.6f}")

    # Save to CSV
    with open(output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['filename', 'date', 'pc_index'])
        writer.writerows(results)

    print(f"\n✅ Results saved to: {output_csv}")