import geopandas as gpd
import json
import matplotlib.pyplot as plt

# Define wetland/wetlandscape name
STUDY_AREA = 'Tavvavuoma'

# Define shapefile path
SHAPEFILE_PATH = f'study_areas/{STUDY_AREA}.shp'

def calculate_bounding_box(shapefile_path, study_area):
    """
    Calculate the bounding box of a shapefile and convert it to the specified format.

    Args:
        shapefile_path (str): Path to the shapefile.
        study_area (str): Name of the study area.

    Returns:
        str: Bounding box in the exact expected format.
    """
    # Load the shapefile using GeoPandas
    gdf = gpd.read_file(shapefile_path)

    # Calculate the bounding box [minx, miny, maxx, maxy]
    bounds = gdf.total_bounds

    # Create a bounding box polygon (no closing coordinate)
    coordinates = [
        [bounds[0], bounds[1]],  # (minx, miny)
        [bounds[2], bounds[1]],  # (maxx, miny)
        [bounds[2], bounds[3]],  # (maxx, maxy)
        [bounds[0], bounds[3]],  # (minx, maxy)
    ]

    # Format output exactly as required
    formatted_bounding_box = f""""{study_area}": ee.Geometry.Polygon(
            {json.dumps([coordinates])})"""

    # # Plot the bounding box
    # fig, ax = plt.subplots()
    # gdf.plot(ax=ax, color='blue', alpha=0.5)
    # x, y = zip(*coordinates + [coordinates[0]])  # Close the polygon for visualization
    # ax.plot(x, y, color='red')
    # plt.title(f'Bounding Box for {study_area}')
    # plt.xlabel('Longitude')
    # plt.ylabel('Latitude')
    # plt.show()

    return formatted_bounding_box

# Generate the bounding box
bounding_box = calculate_bounding_box(SHAPEFILE_PATH, STUDY_AREA)

# Print the final result exactly as expected
print(bounding_box)
