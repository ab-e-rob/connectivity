import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Read the CSV file
df = pd.read_csv('cc_results/gcf_values/gcf_values_2019.csv', delimiter=',')

# Transpose
df = df.T

# first row as the header
new_header = df.iloc[0]
df = df[1:]
df.columns = new_header

# Convert columns to numeric to avoid slicing issues
df.columns = pd.to_numeric(df.columns)

# put first column as index
df.reset_index(inplace=True)
df.rename(columns={'index': 'Date'}, inplace=True)
df.set_index('Date', inplace=True)
df.index = pd.to_datetime(df.index, format='%Y%m%d', errors='coerce')

print(df.head())


# Group by month and aggregate the GCF values
monthly_df = df.groupby(df.index.to_period('M')).mean()

# Convert Period index to datetime for plotting
monthly_df.index = monthly_df.index.to_timestamp()

# Create a colormap
cmap = cm.get_cmap('summer', len(monthly_df.index))

# Plot the GCF values as a function of distance for each month
plt.figure(figsize=(10, 6))
for i, month in enumerate(monthly_df.index):
    plt.plot(monthly_df.columns, monthly_df.loc[month], marker='o', label=month.strftime('%Y-%m'), color=cmap(i), markersize=1)

plt.xlabel('Distance (m)', fontsize=15)
plt.ylabel('GCF', fontsize=15)
plt.title('Monthly GCF Values 0-10km', fontsize=18)
plt.legend(title='Month', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=15)
plt.tight_layout()
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
# save
plt.savefig('cc_results/gcf_values/gcf_values_distance_monthly.png',bbox_inches='tight')
plt.show()

# Filter for January and July
january_df = monthly_df.loc['2019-01']
july_df = monthly_df.loc['2019-07']

# Plot overlapping histograms
plt.figure(figsize=(12, 6))
plt.hist(january_df.values.flatten(), bins=20, alpha=0.5, label='January', color='blue')
plt.hist(july_df.values.flatten(), bins=20, alpha=0.5, label='July', color='red')

plt.xlabel('GCF Value')
plt.ylabel('Frequency')
plt.title('Histogram of GCF Values for January and July')
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()

# Create distance bins
distance_intervals = [(i, i+20) for i in range(0, 1000, 20)]
bin_labels = [f'{start}-{end}' for start, end in distance_intervals]

# Create a DataFrame to store binned GCF values
binned_gcf = pd.DataFrame(index=df.index, columns=bin_labels)



# Bin the GCF values
for start, end in distance_intervals:
    bin_label = f'{start}-{end}'
    columns_in_bin = [col for col in df.columns if start <= col < end]
    binned_gcf[bin_label] = df.loc[:, columns_in_bin].mean(axis=1)

# save the binned GCF values to a CSV file
binned_gcf.to_csv('cc_results/gcf_values/binned_gcf_values_2019.csv')

# Compute the variance for each distance bin across all dates
variance_df = binned_gcf.var(axis=0)

# Find the distance bin with the highest variance
max_variance_bin = variance_df.idxmax()
max_variance_value = variance_df.max()

print(f"The distance bin with the highest variance is: {max_variance_bin} (Variance: {max_variance_value})")

# Plotting the variance for each distance bin
plt.figure(figsize=(12, 6))
plt.plot(variance_df.index, variance_df.values, marker='o', color='blue', markersize=5)

plt.xlabel('Distance Bin')
plt.ylabel('Variance of GCF Values')
plt.title('Variance of GCF Values Across All Dates for Each Distance Bin')
plt.xticks(rotation=45)
plt.tight_layout()
# save
plt.savefig('cc_results/gcf_values/variance_gcf_values.png')
plt.show()
