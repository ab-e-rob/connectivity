import geopandas as gpd
import matplotlib.pyplot as plt
import os
import pandas as pd
import re

aoi = 'Prypiat'
input_dir = f'cc_results/wetlandwater_cc/{aoi}'
output_dir = 'cc_results/spatial_join_analysis'
output_file = f'{output_dir}/{aoi}_spatial_joins.csv'

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

# Initialize result storage
results_list = []
buffer_distance = 0  # set to 0 for now to avoid artificial merges
min_overlap_area = 1  # set a threshold for meaningful intersection

# Ensure previous_gdf includes a unique ID for tracking
previous_gdf = None

for file in sorted(os.listdir(input_dir)):
    if file.endswith('.shp'):
        gdf = gpd.read_file(os.path.join(input_dir, file)).to_crs(epsg=3035)
        gdf['component_id'] = gdf.index
        date_str = re.search(r'(\d{8})', file).group(1)

        gdf["geometry"] = gdf.geometry.buffer(buffer_distance)
        total_area = gdf.area.sum()
        num_connected_components = len(gdf)

        num_merges = 0
        num_fragmentations = 0
        num_new_components = 0
        persistent_components = 0
        from_fragmentation = 0
        from_merge = 0

        if previous_gdf is not None:
            previous_gdf["geometry"] = previous_gdf.geometry.buffer(buffer_distance)
            join_df = gpd.sjoin(gdf, previous_gdf, how='left', predicate='intersects', lsuffix='curr', rsuffix='prev')

            join_df = join_df.dropna(subset=['component_id_prev'])
            joined_ids = join_df[['component_id_curr', 'component_id_prev']]

            # Groupings
            frag_group = joined_ids.groupby('component_id_prev')['component_id_curr'].nunique()
            merge_group = joined_ids.groupby('component_id_curr')['component_id_prev'].nunique()

            # Fragmentations: 1 previous ➝ many current
            num_fragmentations = (frag_group > 1).sum()
            from_fragmentation = (frag_group > 1).sum()

            # Merges: many previous ➝ 1 current
            num_merges = (merge_group > 1).sum()
            from_merge = (merge_group > 1).sum()

            # Persistent: 1 prev ➝ 1 curr (exact match)
            persistent_matches = joined_ids.groupby('component_id_curr')['component_id_prev'].nunique()
            persistent_components = (persistent_matches == 1).sum()

            prev_matched_ids = set(joined_ids['component_id_curr'])
            all_current_ids = set(gdf['component_id'])
            new_components = all_current_ids - prev_matched_ids
            num_new_components = len(new_components)

        # Append to results
        results_list.append({
            'date': date_str,
            'total_area': total_area,
            'num_connected_components': num_connected_components,
            'num_merges': num_merges,
            'num_fragmentations': num_fragmentations,
            'num_new_components': num_new_components,
            'persistent_components': persistent_components,
            'from_fragmentation': from_fragmentation,
            'from_merge': from_merge
        })

        previous_gdf = gdf.copy()

# Convert results to DataFrame
results_df = pd.DataFrame(results_list)
results_df['date'] = pd.to_datetime(results_df['date'], format='%Y%m%d')

### LOAD PRECIPITATION DATA AND ADD TO RESULTS_DF #######

# Load precipitation data
precip_df = pd.read_csv('europe_precip/precip_results/aggregated_precipitation_eobs.csv')
precip_df['time'] = pd.to_datetime(precip_df['time'])
precip_df.set_index('time', inplace=True)

# Get precipitation values for the current AOI
if aoi not in precip_df.columns:
    raise ValueError(f"{aoi} not found in precipitation CSV columns.")

results_df['precipitation_mm'] = results_df['date'].map(precip_df[aoi])


# Save results
results_df.to_csv(output_file, index=False)
print(f"Spatial join & fragmentation analysis saved to {output_file}")

# PLOT TOTAL AREA, CONNECTED COMPONENTS, MERGES, AND FRAGMENTATIONS #######

# Create the first figure for the time series plot
fig1, (ax_precip1, ax1) = plt.subplots(2, 1, figsize=(14, 12), sharex=True, gridspec_kw={'height_ratios': [1, 3]})

# Top plot for precipitation (time series)
ax_precip1.plot(results_df['date'], results_df['precipitation_mm'], marker='o', linestyle='--', color='dodgerblue', label='Precipitation (mm)')
ax_precip1.set_ylabel('Precipitation (mm)')
# ax_precip1.tick_params(axis='y', labelcolor='dodgerblue')
ax_precip1.set_title(f'Spatial join analysis — {aoi}')
# ax_precip1.legend(loc='upper left')

# Secondary axis for total area
ax2_precip = ax_precip1.twinx()
ax2_precip.plot(results_df['date'], results_df['total_area'], marker='o', linestyle='-', color='grey', label='Water extent (m2)')
ax2_precip.set_ylabel('Water extent (m2)')
#ax2_precip.tick_params(axis='y')


# Bottom plot for connected components & events (time series)

ax1.plot(results_df['date'], results_df['num_merges'], marker='o', linestyle='-', color='green', label='Merges')
ax1.plot(results_df['date'], results_df['num_fragmentations'], marker='o', linestyle='-', color='purple', label='Fragmentations')
ax1.plot(results_df['date'], results_df['num_new_components'], marker='o', linestyle='-', color='orange', label='New Components')
ax1.set_ylabel('Counts')
ax1.legend(loc='upper left')
ax1.set_xlabel('Date')

ax1.plot(results_df['date'], results_df['num_connected_components'], marker='o', linestyle='-', color='#167591', label='Connected Components')
ax1.set_ylabel('Connected Components')

# Adjust layout
plt.xticks(rotation=45)
plt.tight_layout()

# Show the first plot (time series)
plt.show()

# PLOT STACKED BAR CHART ######

# Create the second figure for the stacked bar chart
fig2, (ax_precip2, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True, gridspec_kw={'height_ratios': [1, 3]})

# Top plot for precipitation (stacked bar chart)
ax_precip2.plot(results_df['date'], results_df['precipitation_mm'], marker='o', linestyle='--', color='dodgerblue', label='Precipitation (mm)')
ax_precip2.set_ylabel('Precipitation (mm)')
# ax_precip2.tick_params(axis='y', labelcolor='dodgerblue')
ax_precip2.set_title(f'Spatial join analysis — {aoi}')
# ax_precip2.legend(loc='upper left')

# Secondary axis for total area
ax2_precip = ax_precip2.twinx()
ax2_precip.plot(results_df['date'], results_df['total_area'], marker='o', linestyle='-', color='grey', label='Water extent (m2)')
ax2_precip.set_ylabel('Water extent (m2)')
#ax2_precip.tick_params(axis='y')

# Bottom plot for stacked bar chart of connected components
bar_width = 1
ax2.bar(results_df['date'], results_df['persistent_components'], width=bar_width, label='Persistent', color='skyblue')
ax2.bar(results_df['date'], results_df['from_fragmentation'], bottom=results_df['persistent_components'], width=bar_width, label='Fragmentation', color='plum')
ax2.bar(results_df['date'], results_df['from_merge'], bottom=results_df['persistent_components'] + results_df['from_fragmentation'], width=bar_width, label='Merge', color='seagreen')
ax2.bar(results_df['date'], results_df['num_new_components'],
       bottom=results_df['persistent_components'] + results_df['from_fragmentation'] + results_df['from_merge'],
       width=bar_width, label='New', color='orange')

ax2.set_ylabel('Number of Connected Components')
ax2.set_xlabel('Date')
ax2.legend(loc='upper left')

# Adjust layout
plt.xticks(rotation=45)
plt.tight_layout()

# Show the second plot (stacked bar chart)
plt.show()