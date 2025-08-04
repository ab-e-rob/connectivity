import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import ruptures as rpt

# --- Parameters ---
aois = {
    'Alam', 'Annsjon', 'Berezinsky', 'Biesbosch', 'Camargue', 'Donauauen', 'Dombes',
    'Dunajske', 'Farnebofjarden', 'Gemenc', 'Havel', 'Helge', 'Hortobagy', 'Hovranomradet',
    'Hutovo', 'Hynna', 'Jijia', 'Kiskunsag', 'Koitelainen', 'Kopacki', 'Kozyansky',
    'Kvisleflaet', 'Lataseno', 'Lonjsko', 'Lough_erne', 'Lubana', 'Martimoaapa',
    'Muraka', 'Neretva', 'Olvassuo', 'Osveiski', 'Ovre_forra', 'Oyeren', 'Patvinsuo',
    'Poleski', 'Prypiat', 'Raba', 'Ronas', 'Scarpe', 'Shatsk', 'Soomaa', 'Sporovsky',
    'Svislochsko', 'Syra', 'Tavvavuoma', 'Teici', 'Tjalmejaure', 'Unterer', 'Vildmosse',
    'Vransko', 'Wieden', 'Wigry'
}

results_dir = 'cc_results/spatial_join_analysis/'
os.makedirs(results_dir, exist_ok=True)

# --- Load Data ---
dfs = []
for aoi in sorted(aois):
    file_path = os.path.join(results_dir, f'{aoi}_spatial_joins_with_graph.csv')
    if os.path.exists(file_path):
        df = pd.read_csv(file_path, parse_dates=['date'])
        df['aoi'] = aoi
        dfs.append(df)
    else:
        print(f"[Warning] File not found: {file_path}")

if not dfs:
    raise ValueError("No input files found.")

df_all = pd.concat(dfs, ignore_index=True).dropna(subset=['date'])

# --- Drop unneeded columns ---
drop_cols = ['precip_mm', 'num_connected_components', 'temp_C', 'total_area', 'graph_mean_component_area', 'closeness_centrality']
numeric_cols = df_all.select_dtypes(include=np.number).columns.difference(drop_cols).tolist()

# --- Correlation heatmap (optional) ---
corr = df_all[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
plt.figure(figsize=(12, 10))
sns.heatmap(corr, mask=mask, cmap='coolwarm', annot=True, fmt=".2f", square=True)
plt.title("Correlation Matrix of Connectivity Metrics")
#plt.show()

# --- Main analysis ---
all_weighted_thresholds = []

for aoi in sorted(df_all['aoi'].unique()):
    site_df = df_all[df_all['aoi'] == aoi].copy()
    metrics = site_df[numeric_cols]

    # Drop zero-variance columns
    metrics = metrics.loc[:, metrics.std() != 0]

    if metrics.shape[1] < 2 or len(metrics) < 10:
        print(f"[Warning] Not enough data or metrics for AOI {aoi}, skipping.")
        continue

    # Standardize
    metrics_z = (metrics - metrics.mean()) / metrics.std()

    # PCA
    pca = PCA(n_components=min(3, metrics_z.shape[1]))
    pcs = pca.fit_transform(metrics_z)
    explained_var = pca.explained_variance_ratio_

    # Weighted signal: combine PC scores weighted by explained variance
    weighted_signal = pcs @ explained_var

    # Changepoint detection (PELT with RBF kernel for better sensitivity)
    algo = rpt.Pelt(model="l2").fit(weighted_signal)
    # Adjust penalty or use a heuristic like 3*log(n) for pen if needed
    alpha = 5
    penalty = alpha * np.var(weighted_signal)
    change_indices = algo.predict(pen=penalty)

    loadings = pd.DataFrame(pca.components_, columns=metrics_z.columns, index=[f"PC{i+1}" for i in range(pcs.shape[1])])

    # Analyze each changepoint segment for direction and drivers
    prev_idx = 0
    for idx in change_indices:
        if idx == 0 or idx >= len(weighted_signal):
            prev_idx = idx
            continue

        # Mean values before and after change point (segments)
        segment_before = weighted_signal[prev_idx:idx]
        segment_after = weighted_signal[idx:change_indices[change_indices.index(idx)+1] if change_indices.index(idx)+1 < len(change_indices) else len(weighted_signal)]

        mean_before = np.mean(segment_before)
        mean_after = np.mean(segment_after)
        direction = np.sign(mean_after - mean_before)
        if direction == 0:
            prev_idx = idx
            continue

        # Weighted average loadings * direction to find top drivers
        weighted_loadings = (explained_var[:, None] * loadings.values).sum(axis=0) * direction
        weighted_loadings_series = pd.Series(weighted_loadings, index=metrics_z.columns).sort_values(ascending=False)

        top_drivers = weighted_loadings_series.head(5).to_dict()

        all_weighted_thresholds.append({
            'site': aoi,
            'component': 'WeightedPC',
            'index': idx,
            'threshold_date': site_df['date'].iloc[idx].strftime('%Y-%m-%d'),
            'connectivity_change': 'increased' if direction > 0 else 'decreased',
            'top_drivers': top_drivers
        })

        prev_idx = idx

# --- Save results ---
out_df = pd.DataFrame(all_weighted_thresholds)
out_df.to_csv(os.path.join(results_dir, 'weighted_connectivity_thresholds.csv'), index=False)
print("Saved labelled connectivity threshold results with top drivers.")
