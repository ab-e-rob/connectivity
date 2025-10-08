import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
import seaborn as sns
import os
from statsmodels.tsa.stattools import acf
from scipy.stats import spearmanr
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from shapely.geometry import mapping
import matplotlib as mpl

# -------------------------------
# Paths & Config
# -------------------------------
BASE_PATH = "cc_results/spatial_join_analysis"
WETLAND_DB_PATH = "study_areas/wetlandscapes_database.csv"
CLIMATE_PATH = os.path.join(BASE_PATH, "combined_all_wetlands_spatial_joins_with_attributes.csv")
THRESHOLDS_PATH = os.path.join(BASE_PATH, "pca_thresholds_new.csv")
SHAPEFILE_PATH = "study_areas/all_study_areas.shp"

AOIS = {
    'Alam', 'Annsjon', 'Berezinsky', 'Biesbosch', 'Camargue', 'Donauauen', 'Dombes',
    'Dunajske', 'Farnebofjarden', 'Gemenc', 'Havel', 'Helge', 'Hortobagy', 'Hovranomradet',
    'Hutovo', 'Jijia', 'Kiskunsag', 'Koitelainen', 'Kopacki', 'Kozyansky',
    'Kvisleflaet', 'Lataseno', 'Lough_erne', 'Lubana', 'Martimoaapa',
    'Muraka', 'Neretva', 'Olvassuo', 'Osveiski', 'Ovre_forra', 'Oyeren', 'Patvinsuo',
    'Poleski', 'Prypiat', 'Ronas', 'Scarpe', 'Shatsk', 'Soomaa', 'Sporovsky',
    'Svislochsko', 'Syra', 'Tavvavuoma', 'Teici', 'Tjalmejaure', 'Unterer', 'Vildmosse',
    'Vransko', 'Wieden', 'Wigry'
}

THREAT_GROUPS = {
    'hydro': ['drainage', 'hydrological regime alteration', 'canalisation', 'poor water management'],
    'agriculture': ['intensive farming', 'overgrazing', 'grazing', 'intensive agriculture'],
    'urban': ['urbanisation', 'industrial activities'],
    'pollution': ['pollution', 'eutrophication', 'acid deposition'],
    'climate': ['climate change', 'water scarcity'],
    'biodiversity': ['invasive species', 'vegetation decline', 'overgrowth', 'overgathering'],
    'disturbance': ['uncontrolled recreation/tourism', 'tourism', 'burning'],
    'extraction': ['resource extraction', 'peat extraction']
}

CONNECTIVITY_METRICS = [
    "total_area",
    "num_connected_components",
    "num_merges",
    "num_fragmentations",
    "num_new_components",
    "persistent_components"
]

# Colors
midnight_green = '#285460'
myrtle_green = '#497D83'
light_blue = '#9BC7CD'
indian_red = '#DF6267'
coral_pink = 'F0958E'

# Colours (using currently)
indigo_dye = '#27456C'
paynes_gray = '#47748B'
powder_blue = '#99BfD5'
light_orange = '#eccca6'
bright_pink = '#e95c6c'
atomic_tangerine = '#f7a088'
light_grey = "#D3D3D3"


plot_climate_threats = False
plot_water_extent_heatmap = False
plot_autocorr_barplot = False
plot_latitude_variability = False
plot_longitude_variability = False

## Set dictionary for the correct names of the metrics
metric_names = {
    "total_area": "Total Area",
    "num_connected_components": "Number of Connected Components",
    "num_merges": "Number of Merges",
    "num_fragmentations": "Number of Fragmentations",
    "num_new_components": "Number of New Components",
    "persistent_components": "Persistent Components",
    "total_ar_sd": "Total Area (ha)",
    "num_conn_sd": "Connected Components",
    "num_merg_sd": "Merges",
    "num_frag_sd": "Fragmentations",
    "num_new__sd": "New Components",
    "persiste_sd": "Persistent Components",
    "conn_var": "Overall Connectivity"
}


# -------------------------------
# Helper Functions
# -------------------------------
def map_threats(threats_raw):
    if pd.isna(threats_raw):
        return []
    threats = [t.strip().lower() for t in str(threats_raw).split(',')]
    return list({group for threat in threats for group, keywords in THREAT_GROUPS.items()
                 if any(k in threat for k in keywords)})

def one_hot_threats(threat_list):
    if isinstance(threat_list, list):
        return {tg: (tg in threat_list) for tg in THREAT_GROUPS.keys()}
    else:
        return {tg: False for tg in THREAT_GROUPS.keys()}

def _norm_name(x):
    s = str(x).strip().lower()
    s = s.replace(" ", "_").replace("-", "_")
    return s

def mean_raster_within_aoi(raster_path, gdf_aoi):
    """Compute mean raster value within the study area (polygon)"""
    with rasterio.open(raster_path) as src:
        out_image, out_transform = mask(src, gdf_aoi.geometry.apply(mapping), crop=True, nodata=np.nan)
        arr = out_image[0].astype(float)
        arr[arr == src.nodata] = np.nan
        return np.nanmean(arr)

# -------------------------------
# Data Loading
# -------------------------------
wetland_db = pd.read_csv(WETLAND_DB_PATH, encoding='latin1').set_index('Name')
wetland_db['threat_categories'] = wetland_db['Threats (general)'].apply(map_threats)

climate_df = pd.read_csv(CLIMATE_PATH)
climate_df['date'] = pd.to_datetime(climate_df['date'], errors='coerce')
climate_df = climate_df.rename(columns={'Name': 'site'})
climate_monthly = climate_df.groupby(['site', pd.Grouper(key='date', freq='M')])[['precip_mm','temp_C']].mean().reset_index()

df_thresh = pd.read_csv(THRESHOLDS_PATH)
df_thresh['threshold_date'] = pd.to_datetime(df_thresh['threshold_date'], errors='coerce')
df_thresh['direction'] = df_thresh['direction'].str.lower()
df_thresh = df_thresh[df_thresh['direction'].isin(['increase','decrease'])]

date_range = pd.date_range(df_thresh['threshold_date'].min(), df_thresh['threshold_date'].max(), freq='D')

# Load water extent
water_dict = {}
for site in AOIS:
    file_path = os.path.join(BASE_PATH, f"{site}_spatial_joins_with_graph.csv")
    if not os.path.exists(file_path):
        continue
    df_w = pd.read_csv(file_path)
    date_col = next((c for c in df_w.columns if 'date' in c.lower() or 'time' in c.lower()), None)
    if not date_col:
        continue
    df_w[date_col] = pd.to_datetime(df_w[date_col], errors='coerce')
    ts = df_w.dropna(subset=[date_col,'total_area']).groupby(date_col)['total_area'].mean().reindex(date_range)
    ts = ts.interpolate('time').bfill().ffill()
    water_dict[site] = (ts - ts.min()) / (ts.max() - ts.min() + 1e-9)

# Compute autocorrelation at 1-year lag
autocorr_dict = {}
for site, ts in water_dict.items():
    try:
        acfs = acf(ts.dropna(), nlags=365, fft=True, missing='conservative')
        autocorr_dict[site] = acfs[365]
    except:
        autocorr_dict[site] = np.nan


# Summarize thresholds per wetland
summary_list = []
for site, group in df_thresh.groupby('site'):
    n_thresh = len(group)
    n_inc = sum(group['direction'] == 'increase')
    n_dec = sum(group['direction'] == 'decrease')

    rho_th, _ = (spearmanr(group['threshold_date'].map(pd.Timestamp.toordinal), range(n_thresh))
                 if n_thresh > 2 else (np.nan, np.nan))
    ts = water_dict.get(site)
    rho_we = spearmanr(ts.index.map(pd.Timestamp.toordinal), ts.values)[0] if ts is not None and ts.notna().sum()>30 else np.nan
    years_span = (group['threshold_date'].max() - group['threshold_date'].min()).days / 365.25 if n_thresh>1 else np.nan
    freq = n_thresh / years_span if years_span and years_span>0 else np.nan

    summary_list.append({
        'site': site,
        'n_thresholds': n_thresh,
        'n_increased': n_inc,
        'n_decreased': n_dec,
        'trend_th': rho_th,
        'trend_we': rho_we,
        'threshold_freq_per_year': freq,
        'water_extent_autocorr': autocorr_dict.get(site, np.nan)
    })

# Add in the barriers to dataframe
barriers_df = (
    climate_df.groupby("site", as_index=True)["barriers"]
    .mean()   # average barriers per site
    .to_frame()
)

thresh_summary_df = pd.DataFrame(summary_list).set_index('site')
thresh_summary_df = thresh_summary_df.join(wetland_db[['threat_categories']])
thresh_summary_df = thresh_summary_df.join(barriers_df)

# Compute autocorrelation for threshold events per site
threshold_autocorr = {}
for site in AOIS:
    ts_thresh = df_thresh[df_thresh['site'] == site].copy()
    if ts_thresh.empty:
        threshold_autocorr[site] = np.nan
        continue
    # binary time series (1 if threshold, 0 if none) aligned to date_range
    ts_bin = pd.Series(0, index=date_range)
    ts_bin[ts_thresh['threshold_date']] = 1
    try:
        acfs_thresh = acf(ts_bin.values, nlags=365, fft=True)
        threshold_autocorr[site] = acfs_thresh[365]  # 1-year lag
    except:
        threshold_autocorr[site] = np.nan

thresh_summary_df['threshold_autocorr'] = thresh_summary_df.index.map(threshold_autocorr)

# One-hot encode threats
threat_onehot = thresh_summary_df['threat_categories'].apply(one_hot_threats).apply(pd.Series)
thresh_summary_df = thresh_summary_df.join(threat_onehot)



# -------------------------------
# Prepare metrics table
# -------------------------------
metrics_df = thresh_summary_df.drop(columns=['threat_categories']).copy().reset_index()  # has 'site' column
metrics_df["site_key"] = metrics_df["site"].apply(_norm_name)

# -------------------------------
# SHAPEFILE PREPARATION ---------
# -------------------------------

# Ensure booleans are integers for GIS
for col in THREAT_GROUPS.keys():
    if col in metrics_df.columns:
        metrics_df[col] = metrics_df[col].astype(int)

# -------------------------------
# Load base study areas shapefile
# -------------------------------
gdf = gpd.read_file(SHAPEFILE_PATH)
gdf["MERGE_SRC"] = gdf["MERGE_SRC"].astype(str)
gdf["site_key"] = gdf["MERGE_SRC"].apply(_norm_name)

# Map sites to AOI polygons
site_to_geom = gdf.set_index('MERGE_SRC')['geometry'].to_dict()

# -------------------------------
# Add climate data (mean precip CV & temp SD) per wetland
# -------------------------------

# Seasons
seasons = ['DJF','MAM','JJA','SON']

precip_cv_rasters = {s: f"D:\\Precip_data_europe\\precip_cv_{s}.tif" for s in seasons}
temp_sd_rasters = {s: f"D:\\Temp_data_europe\\temp_sd_{s}.tif" for s in seasons}


# Collect seasonal climate data per site
climate_data = {}
for site in AOIS:
    geom = gpd.GeoDataFrame({'geometry':[site_to_geom.get(site)]}, crs=gdf.crs)
    if geom.empty or geom.geometry.isna().all():
        continue

    data = {}
    for s in seasons:
        try:
            data[f'precip_cv_{s}'] = mean_raster_within_aoi(precip_cv_rasters[s], geom)
        except:
            data[f'precip_cv_{s}'] = np.nan
        try:
            data[f'temp_sd_{s}'] = mean_raster_within_aoi(temp_sd_rasters[s], geom)
        except:
            data[f'temp_sd_{s}'] = np.nan

    climate_data[site] = data

# Convert to DataFrame
climate_df_new = pd.DataFrame.from_dict(climate_data, orient='index')
climate_df_new.index.name = 'site'


# invert metrics so that higher values indicate more stable climate
#climate_df_new['precip_cv'] = 1 / climate_df_new['precip_cv']  # Invert precip_cv
#climate_df_new['temp_sd'] = 1 / climate_df_new['temp_sd']      # Invert temp_sd


# Normalize site names
thresh_summary_df.index = thresh_summary_df.index.str.strip().str.lower()
climate_df_new.index = climate_df_new.index.str.strip().str.lower()

# Join
thresh_summary_df = thresh_summary_df.join(climate_df_new)

# -------------------------------
# Correlation matrix
# -------------------------------
# Add seasonal columns
seasonal_climate_cols = [f'precip_cv_{s}' for s in seasons] + [f'temp_sd_{s}' for s in seasons]

corr_cols = [
    'n_thresholds','n_increased','n_decreased','trend_th','trend_we',
    'threshold_freq_per_year','water_extent_autocorr','threshold_autocorr',
    'barriers'
] + list(THREAT_GROUPS.keys()) + seasonal_climate_cols

corr_df = thresh_summary_df[corr_cols].dropna()

corr_matrix = corr_df.corr(method='spearman')

# -------------------------------
# Compute correlation coefficients and p-values
# -------------------------------
def corr_with_pvalues(df, cols):
    corr = pd.DataFrame(np.zeros((len(cols), len(cols))), index=cols, columns=cols)
    pvals = pd.DataFrame(np.ones((len(cols), len(cols))), index=cols, columns=cols)
    for i, c1 in enumerate(cols):
        for j, c2 in enumerate(cols):
            if i <= j:
                r, p = spearmanr(df[c1], df[c2], nan_policy="omit")
                corr.loc[c1, c2] = corr.loc[c2, c1] = r
                pvals.loc[c1, c2] = pvals.loc[c2, c1] = p
    return corr, pvals

corr_matrix, pval_matrix = corr_with_pvalues(thresh_summary_df, corr_cols)



# -------------------------------
# Merge attributes into shapefile
# -------------------------------
merged = gdf.merge(
    metrics_df.drop(columns=["site"]),
    on="site_key",
    how="left",
    suffixes=("", "_m")
)

# Reorder geometry column last
geom = merged.geometry
merged = merged[[c for c in merged.columns if c != "geometry"]]
merged = merged.set_geometry(geom)

# -------------------------------
# Shapefile-friendly renames and types
# -------------------------------
rename_for_shp = {
    "n_thresholds": "n_thresh",
    "n_increased": "n_increase",
    "n_decreased": "n_decrease",
    "trend_th": "trnd_thr",
    "trend_th_pval": "thr_pval",
    "trend_we": "trnd_wext",
    "trend_we_pval": "wext_pval",
    "threshold_freq_per_year": "thr_freq",
    "water_extent_autocorr": "autocorr",
    "precip_mean": "precip",
    "temp_mean": "temp",
    # threats
    "hydro": "hydro",
    "agriculture": "agricult",
    "urban": "urban",
    "pollution": "pollute",
    "climate": "climate",
    "biodiversity": "biodiv",
    "disturbance": "disturb",
    "extraction": "extract",
    "site_key": "site_key",
}
shp_gdf = merged.rename(columns={k:v for k,v in rename_for_shp.items() if k in merged.columns})

# Convert nullable Int64 to float (Shapefile-friendly)
for c in shp_gdf.columns:
    if c == "geometry":
        continue
    if str(shp_gdf[c].dtype).startswith("Int"):
        shp_gdf[c] = shp_gdf[c].astype(float)

# -------------------------------
# Add connectivity metrics mean & SD per wetland
# -------------------------------
connectivity_metrics = [
    "total_area",
    "num_connected_components",
    "num_merges",
    "num_fragmentations",
    "num_new_components",
    "persistent_components"
]

metric_stats = []
for site in AOIS:
    file_path = os.path.join(BASE_PATH, f"{site}_spatial_joins_with_graph.csv")
    if not os.path.exists(file_path):
        continue
    df_site = pd.read_csv(file_path)
    existing_metrics = [m for m in connectivity_metrics if m in df_site.columns]
    if not existing_metrics:
        continue

    stats = {"site": site}
    for m in existing_metrics:
        stats[f"{m}_mean"] = df_site[m].mean()
        stats[f"{m}_sd"] = df_site[m].std()
    metric_stats.append(stats)

metrics_stats_df = pd.DataFrame(metric_stats)
metrics_stats_df["site_key"] = metrics_stats_df["site"].apply(_norm_name)

# Merge connectivity stats into shapefile
shp_gdf = shp_gdf.merge(metrics_stats_df.drop(columns=["site"]), on="site_key", how="left")

# Short Shapefile-friendly metric names
rename_metrics_shp = {}
for m in connectivity_metrics:
    rename_metrics_shp[f"{m}_mean"] = f"{m[:8]}_mn"
    rename_metrics_shp[f"{m}_sd"] = f"{m[:8]}_sd"

shp_gdf = shp_gdf.rename(columns=rename_metrics_shp)

# Ensure numeric types are Shapefile-friendly
for c in shp_gdf.columns:
    if c == "geometry":
        continue
    if str(shp_gdf[c].dtype).startswith("Int"):
        shp_gdf[c] = shp_gdf[c].astype(float)

# -------------------------------
# Save Shapefile
# -------------------------------
shp_path_metrics = "study_areas/study_areas_with_thresholds_and_metrics.shp"
os.makedirs(os.path.dirname(shp_path_metrics), exist_ok=True)
shp_gdf.to_file(shp_path_metrics, driver="ESRI Shapefile")
print(f"Saved Shapefile with thresholds and connectivity metrics: {shp_path_metrics}")

# -------------------------------
# Calculate metric variability --
# -------------------------------

# List of SD columns in the shapefile for connectivity metrics
metric_sd_cols = [
    'total_ar_sd', 'num_conn_sd', 'num_merg_sd',
    'num_frag_sd', 'num_new__sd', 'persiste_sd'
]
# Reproject to WGS84 to get latitude and longitude
shp_gdf_wgs = shp_gdf.to_crs(epsg=4326)
shp_gdf_wgs['lon'] = shp_gdf_wgs.geometry.centroid.x
shp_gdf_wgs['lat'] = shp_gdf_wgs.geometry.centroid.y

all_metrics = metric_sd_cols + ['conn_var']

custom_cmap = mpl.colors.LinearSegmentedColormap.from_list(
    "custom_corr_cmap",
    [indigo_dye, light_grey, bright_pink]
)

# -------------------------------
# Compute correlation coefficients and p-values
# -------------------------------
def corr_with_pvalues(df, cols):
    corr = pd.DataFrame(np.zeros((len(cols), len(cols))), index=cols, columns=cols)
    pvals = pd.DataFrame(np.ones((len(cols), len(cols))), index=cols, columns=cols)
    for i, c1 in enumerate(cols):
        for j, c2 in enumerate(cols):
            if i <= j:
                r, p = spearmanr(df[c1], df[c2], nan_policy="omit")
                corr.loc[c1, c2] = corr.loc[c2, c1] = r
                pvals.loc[c1, c2] = pvals.loc[c2, c1] = p
    return corr, pvals

corr_matrix, pval_matrix = corr_with_pvalues(thresh_summary_df, corr_cols)

# -------------------------------
# Mapping variable names to readable labels
# -------------------------------
metric_labels = {
    'n_thresholds': 'No. thresholds per year',
    'n_increased': 'No. increases',
    'n_decreased': 'No. decreases',
    'threshold_freq_per_year': 'Threshold frequency',
    'water_extent_autocorr': 'Water extent autocorr',
    'threshold_autocorr': 'Threshold events autocorr'
}

climate_labels = {}
for s in seasons:
    climate_labels[f'precip_cv_{s}'] = f"{s} Precipitation CV"
    climate_labels[f'temp_sd_{s}'] = f"{s} Temperature SD"

threat_labels = {
    'hydro': 'Hydrology',
    'agriculture': 'Agriculture',
    'urban': 'Urban',
    'pollution': 'Pollution',
    'climate': 'Climate',
    'biodiversity': 'Biodiversity',
    'disturbance': 'Disturbance',
    'extraction': 'Extraction',
    'barriers': 'Barriers'
}

# -------------------------------
# Plot 1: Climate & Threat Correlations
# -------------------------------
if plot_climate_threats:
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={'width_ratios':[1,1]})

    # -------------------------------
    # --- Climate heatmap ---
    # -------------------------------
    climate_vars = seasonal_climate_cols  # e.g., precip_cv_DJF, temp_sd_DJF, ...
    climate_metrics = [
        'n_thresholds', 'n_increased', 'n_decreased',
        'threshold_freq_per_year', 'water_extent_autocorr', 'threshold_autocorr'
    ]

    climate_corrs = corr_matrix.loc[climate_metrics, climate_vars]
    climate_pvals = pval_matrix.loc[climate_metrics, climate_vars]
    annot_climate = climate_pvals.applymap(lambda p: "*" if p <= 0.05 else "")

    # Create dedicated colorbar axis
    cbar_ax1 = fig.add_axes([0.91, 0.55, 0.015, 0.35])

    sns.heatmap(
        climate_corrs,
        annot=annot_climate,
        fmt="",
        cmap=custom_cmap,
        center=0,
        ax=axes[0],
        cbar=True,
        cbar_ax=cbar_ax1,
        square=False
    )

    # Readable labels
    axes[0].set_xticklabels([c.replace('_', ' ').title() for c in climate_vars], rotation=45, ha='right')
    axes[0].set_xticklabels([climate_labels.get(c, c) for c in climate_vars], rotation=45, ha='right')
    axes[0].set_yticklabels([metric_labels.get(c, c) for c in climate_metrics], rotation=0)
    axes[0].set_title("Threshold Metrics vs Climate")

    # -------------------------------
    # --- Threats heatmap ---
    # -------------------------------
    threat_metrics = climate_metrics  # same threshold metrics
    threat_vars = list(THREAT_GROUPS.keys()) + ["barriers"]

    threat_corrs = corr_matrix.loc[threat_metrics, threat_vars]
    threat_pvals = pval_matrix.loc[threat_metrics, threat_vars]
    annot_threats = threat_pvals.applymap(lambda p: "*" if p <= 0.05 else "")

    # Dedicated colorbar axis
    cbar_ax2 = fig.add_axes([0.91, 0.1, 0.015, 0.35])

    sns.heatmap(
        threat_corrs,
        annot=annot_threats,
        fmt="",
        cmap=custom_cmap,
        center=0,
        ax=axes[1],
        cbar=True,
        cbar_ax=cbar_ax2,
        square=False
    )

    axes[1].set_xticklabels([threat_labels.get(c,c) for c in threat_vars], rotation=45, ha='right')
    axes[1].set_yticklabels([metric_labels.get(c,c) for c in threat_metrics], rotation=0)
    axes[1].set_title("Threshold Metrics vs Threats")

    plt.tight_layout(rect=[0, 0, 0.9, 1])  # leave space for colorbars
    os.makedirs("figures/threshold_analysis", exist_ok=True)
    plt.savefig("figures/threshold_analysis/threshold_climate_threats_correlation_heatmaps.svg")
    plt.show()
# -------------------------------
# Plot 2: Water Extent + Threshold Events (Autocorr Order)
# -------------------------------

if plot_water_extent_heatmap == True:
    ordered_sites = sorted(autocorr_dict.keys(), key=lambda s: autocorr_dict[s] if not np.isnan(autocorr_dict[s]) else -np.inf)
    site_to_y = {site:i for i, site in enumerate(ordered_sites)}

    df_plot = df_thresh[df_thresh['site'].isin(site_to_y)].copy()
    df_plot['y_val'] = df_plot['site'].map(site_to_y)
    df_plot['color'] = df_plot['direction'].map({'increase':indigo_dye,'decrease':bright_pink})

    water_matrix = np.full((len(ordered_sites), len(date_range)), np.nan)
    for site, ts in water_dict.items():
        if site in site_to_y:
            water_matrix[site_to_y[site],:] = ts.values

    xmin = mdates.date2num(date_range.min())
    xmax = mdates.date2num(date_range.max())

    fig, (ax_heat, ax_threat) = plt.subplots(ncols=2, figsize=(20,14), gridspec_kw={'width_ratios':[19,3]}, sharey=True)

    # Water extent heatmap
    ax_heat.imshow(water_matrix, aspect='auto', cmap='Greys', interpolation='nearest', extent=[xmin,xmax,-0.5,len(ordered_sites)-0.5], alpha=0.3, origin='lower', vmin=np.nanpercentile(water_matrix,5), vmax=np.nanpercentile(water_matrix,95))
    for _, row in df_plot.iterrows():
        ax_heat.vlines(mdates.date2num(row['threshold_date']), row['y_val']-0.5, row['y_val']+0.5, color=row['color'], linewidth=3)

    ax_heat.set_xlim(xmin,xmax)
    ax_heat.xaxis_date()
    fig.autofmt_xdate()
    ax_heat.set_ylabel("")
    ax_heat.set_xlabel("")
    ax_heat.set_title("")
    ax_heat.set_yticks(range(len(ordered_sites)))
    ax_heat.set_yticklabels(ordered_sites)
    ax_heat.set_ylim(-0.5,len(ordered_sites)-0.5)
    ax_heat.tick_params(axis='y', labelsize=12)
    ax_heat.tick_params(axis='x', labelsize=12, rotation=0)
    for y in np.arange(-0.5,len(ordered_sites),1):
        ax_heat.axhline(y=y, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    # Threats panel
    ax_threat.set_xlim(0,len(THREAT_GROUPS)+1)
    ax_threat.set_ylim(-0.5,len(ordered_sites)-0.5)
    ax_threat.set_xticks([i+0.5 for i in range(len(THREAT_GROUPS))])
    ax_threat.set_xticklabels(THREAT_GROUPS.keys(), rotation=90)
    ax_threat.tick_params(axis='x', labelsize=12)
    ax_threat.tick_params(axis='y', which='both', left=False, labelleft=False)

    colour_palette = ['#325885', '#386194', '#3e6ba3', '#4e7fbc', '#6b94c7', '#97b4d8', '#b5cae3', '#c4d4e9']
    dot_radius = 70
    for site, y in site_to_y.items():
        if site not in wetland_db.index:
            continue
        threats = wetland_db.at[site,'threat_categories']
        if not threats:
            continue
        for i, tg in enumerate(THREAT_GROUPS.keys()):
            if tg in threats:
                ax_threat.scatter(i+0.5, y, s=dot_radius, color=colour_palette[i % len(colour_palette)], edgecolor='black', linewidth=0.5, zorder=10)



    # Legend
    legend_patches = [mpatches.Patch(color=indigo_dye, label='Increased'), mpatches.Patch(color=bright_pink, label='Decreased')]
    ax_heat.legend(handles=legend_patches, title='Connectivity Change', loc='upper center', bbox_to_anchor=(0.5,-0.05), fontsize=14, title_fontsize=14)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.05)
    plt.savefig('figures/threshold_analysis/threshold_events_heatmap_with_threats_ordered_by_autocorr.svg')
    plt.show()

# -------------------------------
# Plot 3: Autocorrelation Strength per Wetland
# -------------------------------

if plot_autocorr_barplot == True:
    # Prepare data
    autocorr_df = (
        pd.DataFrame.from_dict(autocorr_dict, orient='index', columns=['autocorr'])
          .reset_index()
          .rename(columns={'index':'site'})
          .sort_values('autocorr')
    )

    # Create figure
    fig, ax = plt.subplots(figsize=(4, 14))
    ax.barh(autocorr_df['site'], autocorr_df['autocorr'], color=indigo_dye)
    ax.set_xlabel("Autocorrelation (365-day lag)", fontsize=12)
    ax.set_ylabel("", fontsize=12)
    ax.tick_params(axis='y', labelsize=12, length=0)
    ax.tick_params(axis='x', labelsize=12)
    ax.set_title("")
    #ax.invert_xaxis()
    plt.tight_layout()
    os.makedirs('figures/threshold_analysis', exist_ok=True)
    fig.savefig('figures/threshold_analysis/autocorrelation_strengths_barplot.svg')
    plt.show()

# -------------------------------
# Plot 4: Latitude vs Variability with Trend Lines
# -------------------------------

if plot_latitude_variability == True:
    fig, axes = plt.subplots(3, 2, figsize=(9, 15))
    axes = axes.flatten()
    for i, metric in enumerate(all_metrics):
        if i >= len(axes):
            break
        ax = axes[i]
        x = shp_gdf_wgs['lat'].values
        y = shp_gdf_wgs[metric].values
        ax.scatter(x, y, s=90, color=indigo_dye, edgecolor='black')

        # Linear trend
        mask = ~np.isnan(x) & ~np.isnan(y)
        if mask.sum() > 1:
            slope, intercept = np.polyfit(x[mask], y[mask], 1)
            ax.plot(x, slope * x + intercept, color=bright_pink, linestyle='--', linewidth=3)

        # Show titles only on the first plot of each row
        if i % 2 == 0:  # First plot in each row
            ax.set_xlabel("Latitude (°)", fontsize=14)
            ax.set_ylabel("Std", fontsize=14)
        else:
            ax.set_xlabel("")
            ax.set_ylabel("")

        ax.tick_params('x', labelsize=14)
        ax.tick_params('y', labelsize=14)
        ax.set_title(f"{metric_names.get(metric, metric)}", fontsize=14)
    plt.tight_layout()
    plt.savefig('figures/latitude_variability_plot.svg', bbox_inches='tight')
    plt.show()

# -------------------------------
# Plot 4: Longitude vs Variability with Trend Lines
# -------------------------------

if plot_longitude_variability == True:
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    for i, metric in enumerate(all_metrics):
        if i >= len(axes):
            break
        ax = axes[i]
        x = shp_gdf_wgs['lon'].values
        y = shp_gdf_wgs[metric].values
        ax.scatter(x, y, s=90, color='orange', edgecolor='black')

        # Linear trend
        mask = ~np.isnan(x) & ~np.isnan(y)
        if mask.sum() > 1:
            slope, intercept = np.polyfit(x[mask], y[mask], 1)
            ax.plot(x, slope * x + intercept, color='red', linestyle='--', linewidth=2)

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Variability (SD)")
        ax.set_title(f"{metric} vs Longitude")
    plt.tight_layout()
    plt.show()

# -------------------------------
# Variance partitioning & driver assignment with dominant landcover
# -------------------------------

import os
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# -------------------------------
# Predictor groups
# -------------------------------
climate_cols = seasonal_climate_cols  # e.g., ['precip_cv_DJF', ...]
threat_cols = list(THREAT_GROUPS.keys()) + ['barriers']
landcover_cols = [
    'pct_tree', 'pct_shr', 'pct_gras', 'pct_crop', 'pct_buil',
    'pct_bare', 'pct_ice', 'pct_wate', 'pct_wetl', 'pct_moss'
]

# -------------------------------
# Create dominant landcover per site
# -------------------------------
lc_classes = {
    'Wetland-dominated': 'pct_wetl',
    'Water-dominated': 'pct_wate',
    'Built-dominated': 'pct_buil',
    'Agriculture-dominated': 'pct_crop',
    'Shrub-dominated': 'pct_shr'
}

def dominant_lc(row, lc_classes):
    vals = {k: row.get(v, 0) for k, v in lc_classes.items()}
    return max(vals, key=vals.get)

# Add dominant landcover
lc_df = shp_gdf.set_index('site_key')[landcover_cols].copy()
lc_df.index = lc_df.index.str.strip().str.lower()
thresh_summary_df = thresh_summary_df.join(lc_df, how='left')
thresh_summary_df['dominant_lc'] = thresh_summary_df.apply(lambda r: dominant_lc(r, lc_classes), axis=1)

# One-hot encode dominant landcover
lc_dummies = pd.get_dummies(thresh_summary_df['dominant_lc'])

# -------------------------------
# Targets
# -------------------------------
targets = ['water_extent_autocorr', 'threshold_autocorr']

# -------------------------------
# Prepare working DataFrame
# -------------------------------
work_df = thresh_summary_df.copy()
for c in threat_cols + landcover_cols:
    if c not in work_df.columns:
        work_df[c] = 0

# Build predictor DataFrame
X_all = pd.concat([
    work_df[climate_cols],
    work_df[threat_cols],
    lc_dummies
], axis=1).fillna(0).astype(float)

# Standardize predictors
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_all), index=X_all.index, columns=X_all.columns)

# -------------------------------
# Helper function: compute R²
# -------------------------------
def compute_r2(y, X):
    Xc = sm.add_constant(X)
    model = sm.OLS(y, Xc, missing='drop').fit()
    return model.rsquared, model

# -------------------------------
# Assign driver label
# -------------------------------
def assign_label(pc, pt, pl, pu, r2f):
    # 1️⃣ Low explanatory power overall → Unexplained
    if r2f < 0.1 or pu > 0.3:
        return 'Unexplained'

    # 2️⃣ Compute dominant driver
    contributions = {'Climate-driven': pc, 'Threat-driven': pt, 'Landcover-driven': pl}
    max_driver, max_val = max(contributions.items(), key=lambda x: x[1])

    # 3️⃣ Strength-based assignment
    if max_val >= 0.35 and (max_val - sorted(contributions.values())[-2]) > 0.1:
        return max_driver
    elif max_val >= 0.3:
        return 'Mostly ' + max_driver.split('-')[0]
    else:
        return 'Mixed'

# -------------------------------
# Update predictor groups dictionary
# -------------------------------
predictor_groups = {
    'Climate': climate_cols,
    'Threats': threat_cols,
    'Landcover': lc_dummies.columns.tolist()
}

# -------------------------------
# Main variance partitioning loop
# -------------------------------
results = {}

for target in targets:
    y = work_df[target].astype(float)
    mask = ~y.isna() & (~X_scaled.isna().all(axis=1))
    if mask.sum() < 6:
        print(f"Skipping {target}: too few sites ({mask.sum()})")
        results[target] = None
        continue

    y_sub = y[mask]
    X_sub_scaled = X_scaled.loc[mask, :]

    # Full model
    r2_full, model_full = compute_r2(y_sub, X_sub_scaled)

    # Partial R² per group
    part_r2 = {}
    for name, cols in predictor_groups.items():
        r2_reduced, _ = compute_r2(y_sub, X_sub_scaled.drop(columns=cols))
        part_r2[name] = max(0, r2_full - r2_reduced)

    unexplained = max(0, 1.0 - r2_full)

    print(f"\nTarget: {target}")
    print(f"Full R² = {r2_full:.3f}")
    for name, r in part_r2.items():
        print(f"{name} contribution: {r:.3f}")
    print(f"Unexplained: {unexplained:.3f}")

    # -------------------------------
    # Per-site contributions (scaled by model R²)
    # -------------------------------
    coefs = model_full.params.drop('const', errors='ignore').reindex(X_sub_scaled.columns).fillna(0)
    contrib_matrix = X_sub_scaled.multiply(coefs, axis=1)
    abs_contrib = contrib_matrix.abs()

    clim_contrib = abs_contrib[climate_cols].sum(axis=1)
    threat_contrib = abs_contrib[threat_cols].sum(axis=1)
    landcover_contrib = abs_contrib[lc_dummies.columns].sum(axis=1)
    total_contrib = clim_contrib + threat_contrib + landcover_contrib + 1e-12

    # Normalize by total contributions first
    pct_clim_raw = clim_contrib / total_contrib
    pct_threat_raw = threat_contrib / total_contrib
    pct_landcover_raw = landcover_contrib / total_contrib

    # Then scale modeled part by global R² to reflect explanatory power
    pct_clim = pct_clim_raw * r2_full
    pct_threat = pct_threat_raw * r2_full
    pct_landcover = pct_landcover_raw * r2_full
    pct_unexplained = 1.0 - r2_full  # residual share applied globally per site


    # -------------------------------
    # Refined label assignment
    # -------------------------------
    def assign_label(pc, pt, pl, pu, r2f):
        # 1️⃣ Low explanatory power overall → Unexplained
        if r2f < 0.1 or pu > 0.3:
            return 'Unexplained'

        # 2️⃣ Compute dominant driver
        contributions = {'Climate-driven': pc, 'Threat-driven': pt, 'Landcover-driven': pl}
        sorted_vals = sorted(contributions.values(), reverse=True)
        max_driver, max_val = max(contributions.items(), key=lambda x: x[1])
        second_val = sorted_vals[1]

        # 3️⃣ Strength-based assignment
        if max_val >= 0.35 and (max_val - second_val) > 0.1:
            return max_driver
        elif max_val >= 0.3:
            return 'Mostly ' + max_driver.split('-')[0]
        else:
            return 'Mixed'


    labels = [
        assign_label(pc, pt, pl, pct_unexplained, r2_full)
        for pc, pt, pl in zip(pct_clim_raw, pct_threat_raw, pct_landcover_raw)
    ]

    # -------------------------------
    # Store results per site
    # -------------------------------
    per_site_df = pd.DataFrame({
        'site': X_sub_scaled.index,
        'pct_climate': pct_clim.values,
        'pct_threats': pct_threat.values,
        'pct_landcover': pct_landcover.values,
        'pct_unexplained': pct_unexplained,  # same for all sites, scaled by R²
        'driver_label': labels,
        'observed': y_sub
    }).set_index('site')

    # -------------------------------
    # Store results per site and per target
    # -------------------------------
    results[target] = {
        'r2_full': r2_full,
        'part_r2': part_r2,
        'unexplained': unexplained,
        'model_full': model_full,
        'per_site': per_site_df
    }

# -------------------------------
# Plotting
# -------------------------------
os.makedirs('figures/threshold_analysis', exist_ok=True)

colors = {
    'Climate (modeled %)': '#1f77b4',
    'Threats (modeled %)': '#ff7f0e',
    'Landcover (modeled %)': '#2ca02c',
    'Unexplained (residual %)': '#d62728'
}

for target in targets:
    info = results.get(target)
    if info is None:
        continue

    per_site = info['per_site']
    per_site = per_site.sort_values(['driver_label', 'pct_climate'], ascending=[True, False])
    sites_plot = per_site.index.tolist()
    ind = range(len(sites_plot))

    fig, ax = plt.subplots(figsize=(10, max(4, 0.18 * len(per_site))))
    ax.barh(ind, per_site['pct_climate'], label='Climate (modeled %)', color=colors['Climate (modeled %)'])
    ax.barh(ind, per_site['pct_threats'], left=per_site['pct_climate'], label='Threats (modeled %)',
            color=colors['Threats (modeled %)'])
    ax.barh(ind, per_site['pct_landcover'], left=per_site['pct_climate'] + per_site['pct_threats'],
            label='Landcover (modeled %)', color=colors['Landcover (modeled %)'])
    ax.barh(ind, per_site['pct_unexplained'],
            left=per_site['pct_climate'] + per_site['pct_threats'] + per_site['pct_landcover'],
            label='Unexplained (residual %)', color=colors['Unexplained (residual %)'])

    ax.set_yticks(ind)
    ax.set_yticklabels(sites_plot)
    ax.set_xlabel("Relative contribution (modeled, normalized)")
    ax.set_title(f"Per-site driver contributions for {target}")
    ax.legend(loc='lower right')
    plt.tight_layout()
    outpath = f'figures/threshold_analysis/driver_contributions_{target}_full.png'
    fig.savefig(outpath, dpi=200)
    print(f"Saved: {outpath}")
    plt.show()

# -------------------------------
# Summary table
# -------------------------------
for target in targets:
    info = results.get(target)
    if info is None:
        continue
    counts = info['per_site']['driver_label'].value_counts()
    print(f"\nDriver counts for {target}:\n{counts}")


