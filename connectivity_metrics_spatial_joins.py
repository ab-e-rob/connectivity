# Wetland connectivity and fragmentation analysis with flood retention metrics

import geopandas as gpd
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import os
import re
from shapely.geometry import Point
from shapely.ops import unary_union
from matplotlib.gridspec import GridSpec
import matplotlib.dates as mdates
import rasterio
from rasterio import features
from shapely.geometry import LineString

# --- USER PARAMETERS ---
aoi = 'Lough_erne'
input_dir = f'cc_results/wetlandwater_cc/{aoi}'
output_dir = 'cc_results/spatial_join_analysis'
precip_file = 'europe_precip/precip_results/aggregated_precipitation_eobs.csv'
os.makedirs(output_dir, exist_ok=True)
output_file = f'{output_dir}/{aoi}_spatial_joins_with_graph.csv'
flow_acc_path = 'flow_accumulation_raster/hyd_eu_acc_15s.tif'

# Check if output already exists
if os.path.exists(output_file):
    print(f"Output file already exists: {output_file}\nSkipping spatial analysis and going directly to plotting.")
    results_df = pd.read_csv(output_file, parse_dates=['date'])
else:
    flow_acc_raster = rasterio.open(flow_acc_path)

    def sample_flow_between(geom1, geom2, raster):
        line = LineString([geom1.centroid, geom2.centroid])
        # Generate evenly spaced points along the line
        num_points = 50
        points = [line.interpolate(i / (num_points - 1), normalized=True) for i in range(num_points)]

        values = []
        for point in points:
            row, col = raster.index(point.x, point.y)
            try:
                value = raster.read(1)[row, col]
                if value > 0:
                    values.append(value)
            except IndexError:
                continue

        return max(values) if values else 1  # Use max accumulation value along the line

    # --- LOAD PRECIPITATION ---
    precip_df = pd.read_csv(precip_file, parse_dates=['time'])
    if aoi in precip_df.columns:
        precip_df = precip_df[['time', aoi]].rename(columns={aoi: 'precip_mm'})
    else:
        raise ValueError(f"Precipitation data for {aoi} not found in precip file.")

    # --- INITIALIZE STORAGE ---
    results = []
    previous_gdf = None
    buffer_distance = 0  # to prevent artificial merging

    # --- FILE LOOP ---
    for file in sorted(os.listdir(input_dir)):
        if not file.endswith('.shp'):
            continue

        gdf = gpd.read_file(os.path.join(input_dir, file)).to_crs(epsg=3035)
        gdf['component_id'] = gdf.index
        gdf['area'] = gdf.geometry.area
        date_str = re.search(r'(\d{8})', file).group(1)
        date = pd.to_datetime(date_str, format='%Y%m%d')

        gdf['geometry'] = gdf.geometry.buffer(buffer_distance)
        total_area = gdf['area'].sum()
        num_connected_components = len(gdf)

        # --- GRAPH CONSTRUCTION ---
        G = nx.Graph()
        for idx, row in gdf.iterrows():
            G.add_node(idx, area=row['area'], geometry=row['geometry'])

        edge_threshold = 10  # in meters
        for i, geom1 in gdf.geometry.items():
            for j, geom2 in gdf.geometry.items():
                if i >= j:
                    continue
                distance = geom1.distance(geom2)
                if geom1.intersects(geom2) or distance <= edge_threshold:
                    # Assign edge weight based on distance (or hydrological criteria)
                    weight = 1 / (distance + 1)  # Inverse of distance, could refine with more hydrological factors
                    # flow_value = sample_flow_between(geom1, geom2, flow_acc_raster)
                    # weight = flow_value  # or normalize: weight = flow_value / max_possible_value
                    G.add_edge(i, j, weight=weight)

        # --- GRAPH METRICS AND CENTRALITY ---
        components = list(nx.connected_components(G))
        component_areas = [sum(G.nodes[n]['area'] for n in comp) for comp in components]

        # Betweenness and closeness centrality
        betweenness = nx.betweenness_centrality(G, weight='weight')
        closeness = nx.closeness_centrality(G, distance='weight')

        # Compute graph metrics
        graph_metrics = {
            'graph_num_components': len(components),
            'graph_largest_component_area': max(component_areas) / 10000,
            'graph_mean_component_area': (sum(component_areas) / len(component_areas)) / 10000,
            'graph_edges': G.number_of_edges(),
            'graph_betweenness': sum(betweenness.values()),
            'graph_closeness': sum(closeness.values()),
        }

        # --- SPATIAL JOIN FOR CHANGE DETECTION ---
        num_merges = num_fragmentations = num_new = persistent = 0
        if previous_gdf is not None:
            # Buffer previous geometries by 5 meters to allow small tolerance in overlap
            prev_buffered = previous_gdf.copy()
            prev_buffered['geometry'] = prev_buffered.geometry.buffer(25)

            # Spatial join with buffered previous geometries
            join_df = gpd.sjoin(gdf, prev_buffered, how='left', predicate='intersects', lsuffix='curr', rsuffix='prev')
            join_df = join_df.dropna(subset=['component_id_prev'])

            # Identify 1-to-1 component matches
            grouped = join_df[['component_id_curr', 'component_id_prev']]
            one_to_one_matches = grouped.groupby('component_id_curr')['component_id_prev'].nunique() == 1
            reverse_matches = grouped.groupby('component_id_prev')['component_id_curr'].nunique() == 1

            # Merge both masks
            curr_ids = one_to_one_matches[one_to_one_matches].index
            prev_ids = reverse_matches[reverse_matches].index

            # Keep only those curr_ids where the match was truly 1-to-1
            truly_persistent_ids = grouped[
                grouped['component_id_curr'].isin(curr_ids) &
                grouped['component_id_prev'].isin(prev_ids)
                ]['component_id_curr'].unique()

            # Track persistent components
            persistent = len(truly_persistent_ids)

            # Fragmentation logic
            fragmented_ids = grouped[~grouped['component_id_curr'].isin(truly_persistent_ids)]['component_id_curr'].unique()
            num_fragmentations = len(fragmented_ids)

            # New components
            matched_ids = set(grouped['component_id_curr'])
            num_new = len(set(gdf['component_id']) - matched_ids)

            # Merges
            merge_group = grouped.groupby('component_id_curr')['component_id_prev'].nunique()
            num_merges = (merge_group > 1).sum()

        # --- MATCH PRECIPITATION ---
        precip_value = precip_df.loc[precip_df['time'] == date, 'precip_mm']
        precip_mm = precip_value.values[0] if not precip_value.empty else None

        # --- STORE ---
        results.append({
            'date': date,
            'total_area': total_area / 10000,
            'num_connected_components': num_connected_components,
            'num_merges': num_merges,
            'num_fragmentations': num_fragmentations,
            'num_new_components': num_new,
            'persistent_components': persistent,
            **graph_metrics,
            'precip_mm': precip_mm,
        })

        # --- INIT OUTPUT DIR FOR SHAPEFILES ---
        shapefile_out_dir = f'{output_dir}/shapefiles/{aoi}'
        os.makedirs(shapefile_out_dir, exist_ok=True)

        # --- ASSIGN UNIQUE COMPONENT ID PER GRAPH COMPONENT ---
        component_id_map = {}
        for comp_id, comp in enumerate(components):
            for idx in comp:
                component_id_map[idx] = f'{date_str}_{comp_id}'  # unique per date

        gdf['comp_id'] = gdf.index.map(component_id_map)
        gdf['btwns'] = gdf.index.map(betweenness)
        gdf['closen'] = gdf.index.map(closeness)

        # --- INIT STATUS FIELD ---
        gdf['status'] = 'new'  # default

        if previous_gdf is not None:
            gdf.loc[gdf['component_id'].isin(truly_persistent_ids), 'status'] = 'persst'
            gdf.loc[gdf['component_id'].isin(fragmented_ids), 'status'] = 'fragm'
            gdf.loc[gdf['component_id'].isin(merge_group[merge_group > 1].index), 'status'] = 'merge'

        # --- TRIM FIELD NAMES TO ≤10 CHARACTERS ---
        gdf = gdf.rename(columns={
            'comp_id': 'cmp_id',
            'btwns': 'btwns',
            'closen': 'closen',
            'status': 'status'
        })

        # --- EXPORT TO SHAPEFILE ---
        out_shapefile = os.path.join(shapefile_out_dir, f'{date_str}_labelled_comps.shp')
        gdf[['cmp_id', 'btwns', 'closen', 'status', 'geometry']].to_file(out_shapefile)

        previous_gdf = gdf.copy()


    # --- SAVE & PLOT ---
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False)

# --- FULL PLOTTING BLOCK WITH 4 PANELS ---
fig = plt.figure(figsize=(18, 14))
gs = GridSpec(4, 1, height_ratios=[1, 1, 1, 2], hspace=0.4)

dates = results_df['date']

# --- PLOT 1: Precipitation ---
ax0 = fig.add_subplot(gs[0])
ax0.plot(dates, results_df['precip_mm'], color='#2a67b8', label='Precipitation (mm)', marker='o')
ax0.set_ylabel('Precipitation (mm)', fontsize=14)
ax0.set_title(f'Total catchment precipitation - {aoi}', fontsize=14)
ax0.legend(loc='upper right', fontsize=13)
ax0.tick_params(axis='both', which='major', labelsize=14)
ax0.xaxis.set_major_locator(mdates.MonthLocator())
ax0.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax0.set_xticks([])

# --- PLOT 2: Water Extent and Maximum Component Size ---
ax1 = fig.add_subplot(gs[1])
ax1.plot(dates, results_df['total_area'], color='#732a6e', linestyle='--', marker='x', label='Water Extent')
ax1.plot(dates, results_df['graph_largest_component_area'], label='Largest Component Area (m²)', color='#ba5fb4', linestyle=':', marker='o')
ax1.set_ylabel('Area (ha)', fontsize=14)
ax1.legend(loc='upper right', fontsize=13)
ax1.set_xticks([])
ax1.tick_params(axis='y', which='major', labelsize=14)


ax1.set_title(f'Water Extent and Maximum Component Size', fontsize=14)
#ax1.xaxis.set_major_locator(mdates.MonthLocator())
#ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

# --- PLOT 3: Betweenness and Closeness ---
ax2 = fig.add_subplot(gs[2])
line1, = ax2.plot(dates, results_df['graph_betweenness'], label='Betweenness Centrality', color='#d1640a', linestyle='-', marker='s')
ax2.set_ylabel('Betweenness Centrality', fontsize=14)
#ax2.set_xlabel('Date', fontsize=16)

ax2b = ax2.twinx()
line2, = ax2b.plot(dates, results_df['graph_closeness'], label='Closeness Centrality', color='#f5b964', linestyle='--', marker='D')
ax2b.set_ylabel('Closeness Centrality', fontsize=14)
ax2b.tick_params(axis='y', labelsize=14)

ax2.set_title(f'Betweenness and Closeness Centrality', fontsize=14)
ax2.xaxis.set_major_locator(mdates.MonthLocator())
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax2.tick_params(axis='y', which='major', labelsize=14)
ax2.set_xticks([])

# Combine legends
lines = [line1, line2]
labels = [line.get_label() for line in lines]
ax2.legend(lines, labels, loc='upper right', fontsize=13)


# --- PLOT 4: Stacked Bar for Spatial Join Types ---
ax3 = fig.add_subplot(gs[3])
ax3.bar(dates, results_df['persistent_components'], label='Persistent', color='skyblue', width=2)
ax3.bar(dates, results_df['num_fragmentations'], bottom=results_df['persistent_components'], label='Fragmentation',
        color='violet', width=2)
bottom_merge = results_df['persistent_components'] + results_df['num_fragmentations']
ax3.bar(dates, results_df['num_merges'], bottom=bottom_merge, label='Merge', color='mediumseagreen', width=2)
bottom_new = bottom_merge + results_df['num_merges']
ax3.bar(dates, results_df['num_new_components'], bottom=bottom_new, label='New', color='#d97a4e', width=2)

ax3.set_ylabel('Number of Connected Components', fontsize=14)
#ax3.set_xlabel('Date', fontsize=16)
ax3.set_title(f'Spatial Join Analysis — {aoi}', fontsize=16)
ax3.tick_params(axis='both', which='major', labelsize=14)
ax3.legend(loc='upper right', fontsize=13)
ax3.xaxis.set_major_locator(mdates.MonthLocator())
ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax3.tick_params(axis='y',labelsize=14)
plt.xticks(rotation=45, fontsize=14)

# head title
#fig.suptitle(f"{aoi}", fontsize=16)

# save fig
plt.savefig(f'figures/cc_analysis/{aoi}_spatial_join_analysis.svg', bbox_inches='tight')

plt.tight_layout()
plt.show()
