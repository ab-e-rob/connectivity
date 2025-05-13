import rasterio
import geopandas as gpd
import numpy as np
from skimage.measure import label, regionprops
from rasterio.mask import mask
from shapely.geometry import shape
import pandas as pd
import os
import re
from datetime import datetime

aois = ['Alam', 'Tjalmejaure']

year = 2024

for aoi in aois:
    print(f"\n--- Processing AOI: {aoi} ---\n")

    #input_dir = f'ndpi/results/{aoi}/wetland_water_masks'
    input_dir = f'ndpi/results/{aoi}/open_water_masks'

    # for filtering out snow dates
    csv_file = f'snow_raster/snow_results/snow_{aoi}.csv'
    snow_df = pd.read_csv(csv_file)
    filtered_dates = snow_df[snow_df['snow_fraction'] < 0.2]['date'].tolist()

    # Function to check if a file's date is in the filtered dates
    def is_valid_file(file_path):
        file_date = os.path.basename(file_path).split('_')[3]  # Assuming date is the 4th part of the filename
        return file_date not in filtered_dates

    # Ensure output directories exist
    if input_dir.endswith('open_water_masks'):
        output_dir = f'cc_results/openwater_cc/{aoi}'
    else:
        output_dir = f'cc_results/wetlandwater_cc/{aoi}'

    os.makedirs(output_dir, exist_ok=True)

    # Read each image file
    input_files = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
        if f.endswith('.tif') and datetime.strptime(re.search(r'(\d{8})T', f).group(1), '%Y%m%d').year == year
    ]

    # Filter input files
    input_files = [file for file in input_files if is_valid_file(file)]

    def process_raster(raster_file):
        # Load the AOI shapefile using geopandas
        shapefile_path = r'study_areas//' + aoi + '.shp'
        aoi_shapefile = gpd.read_file(shapefile_path)

        # Open the raster file and apply the AOI mask
        with rasterio.open(raster_file) as src:
            # Mask the raster using the AOI shapefile
            out_image, out_transform = mask(src, aoi_shapefile.geometry, crop=True)

            # Extract the date using regular expression
            date_match = re.search(r'(\d{8})T', raster_file)
            date = date_match.group(1) if date_match else 'unknown_date'

            # print unique values - debugging
            #print(f"Unique values in {raster_file}: {np.unique(out_image)}")

            # Check the number of unique values in the raster
            unique_values = np.unique(out_image[0])
            if len(unique_values) != 2:
                print(f"Skipping {raster_file} due to non-binary values: {unique_values}")
                return None, None, None, None

            # Update the metadata to match the clipped raster
            out_meta = src.meta.copy()
            out_meta.update({
                "driver": "GTiff",
                "count": 1,
                "dtype": 'float32',
                "crs": src.crs,
                "transform": out_transform,
                "width": out_image.shape[2],
                "height": out_image.shape[1]
            })

        return out_image[0], out_transform, src.crs, date


    def connfun(Imap, Iphase, Iway, Isize, min_size=200):
        # Start off with error values
        connob = -1
        stats = -1
        cf = -1

        # Check that the connectivity type is valid (ie. 4 or 8)
        if Iway not in [4, 8]:
            print('ERROR: Can only use 4 or 8 way connectivity')
            connob = -1
            return connob, stats, cf

        # change values of -3.4028235e+38 to nan
        Imap[Imap == -3.4028235e+38] = 1

        binaryvals = np.unique(Imap)

        if len(binaryvals) != 2:
            print('ERROR: Can only use a binary map with two values')
            connob = -1
            return connob, stats, cf

        # Check that the phase user wants to check connectivity for is valid
        connob = Imap.copy()
        if Iphase == binaryvals[0]:
            connob[connob == binaryvals[0]] = 1
            connob[connob == binaryvals[1]] = 0
        elif Iphase == binaryvals[1]:
            connob[connob == binaryvals[1]] = 1
            connob[connob == binaryvals[0]] = 0
        else:
            print('ERROR: Phase must be one of map values')
            connob = -1
            return connob, stats, cf

        Xdim = connob.shape[1]
        Ydim = connob.shape[0]
        cell_count = Xdim * Ydim

        # Count cells with chosen phase
        stats = {}
        stats['phase_count'] = np.sum(connob == 1)
        stats['prop_total'] = stats['phase_count'] / cell_count

        # Look for connected components and label with unique number
        connob = label(connob, connectivity=2 if Iway == 8 else 1)
        num = connob.max()
        stats['num_components'] = num

        # Count cells for each object
        temp = np.unique(connob)
        stats['components'] = temp[1:]  # Strip out zero as it is not an object
        stats['components_count'] = np.array(
            [np.sum(connob == comp) for comp in stats['components']])  # Count cells in objects
        stats['components_area'] = stats['components_count'] * Isize * Isize  # Calculate real area of objects
        stats['components_rel_phase'] = stats['components_count'] / stats[  # Calculate relative to total phase
            'phase_count']

        stats['min_comp_count'] = np.min(stats['components_count'])  # Calculate min
        stats['mean_comp_count'] = np.mean(stats['components_count'])  # Calculate mean
        stats['max_comp_count'] = np.max(stats['components_count'])  # Calculate max

        stats['percX'] = 0
        stats['percY'] = 0

        # Find x and y sizes for each component
        stats['components_xmax'] = np.zeros(stats['num_components'])
        stats['components_ymax'] = np.zeros(stats['num_components'])
        stats['component_throatX'] = np.zeros(stats['num_components'])

        for iloop in range(1, stats['num_components'] + 1):
            row, column = np.where(connob == iloop)  # Get indices where object appears
            stats['components_xmax'][iloop - 1] = np.max(column) - np.min(column) + 1  # Calculate x size
            stats['components_ymax'][iloop - 1] = np.max(row) - np.min(row) + 1  # Calculate y size
            # Identify percolating components
            if np.min(column) == 0 and np.max(column) == Xdim - 1:
                stats['percX'] += 1
            if np.min(row) == 0 and np.max(row) == Ydim - 1:
                stats['percY'] += 1
            # Calculate throats (ie. min connecting area) for each component
            stats['component_throatX'][iloop - 1] = np.min(np.bincount(column))

            # remove components that are too small
            if stats['components_count'][iloop - 1] < min_size:
                connob[connob == iloop] = 0  # Remove small components by setting their label to 0

        # Recalculate stats after removing small components
        connob = label(connob, connectivity=2 if Iway == 8 else 1)
        num = connob.max()

        stats['num_components'] = num - 1  # Exclude background label (0)
        stats['components_count'] = np.array([np.sum(connob == comp) for comp in np.unique(connob) if comp != 0])
        stats['components_area'] = stats['components_count'] * Isize * Isize  # Recalculate areas

        # print number of components
        print(f"Number of components: {stats['num_components']}")

        return connob, stats, cf

    def raster2gdf(raster, transform, crs="EPSG:3035"):
        """
        Converts a raster array of connected components into a GeoDataFrame.

        Parameters:
        - raster: 2D numpy array of labeled connected components
        - transform: affine transformation of the raster
        - crs: target coordinate reference system (default: EPSG:3035)

        Returns:
        - gdf: GeoDataFrame with vectorized connected components
        """
        raster = raster.astype(np.int32)
        shapes = rasterio.features.shapes(raster, transform=transform)

        geometries = []
        labels = []

        for geom, value in shapes:
            if value != 0:  # Exclude background
                geometries.append(shape(geom))
                labels.append(int(value))

        # Create the GeoDataFrame, now including the 'component' label as well
        gdf = gpd.GeoDataFrame({"component": labels, "geometry": geometries}, crs="EPSG:4326")

        # Add 'component' column directly to the GeoDataFrame
        gdf['component'] = labels

        # Reproject to the desired CRS (EPSG:3035)
        gdf = gdf.to_crs(epsg=3035)

        # Dissolve the connected components to ensure each component is a single polygon
        gdf = gdf.dissolve(by="component")

        gdf = gdf.reset_index()

        return gdf

    for raster_file in input_files:
        print(f"Processing {raster_file}...")
        raster_array, transform, crs, date = process_raster(raster_file)
        labeled_raster, stats, cf = connfun(raster_array, Iphase=1, Iway=8, Isize=10)
        print(f'Converting {raster_file} to GeoDataFrame...')
        gdf = raster2gdf(labeled_raster, transform, crs)

        # Save the connected components shapefile
        shapefile_path = f'{output_dir}/{os.path.splitext(os.path.basename(raster_file))[0]}_connected_components.shp'
        gdf.to_file(shapefile_path, driver="ESRI Shapefile")
        print(f"Connected components saved to {shapefile_path}")

