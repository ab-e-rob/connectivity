import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.nonparametric.smoothers_lowess import lowess
import os

# PARAMETERS ############################################################################################################
aoi = 'Tjalmejaure'
year = 2024


# Select the plots #######################################################################################################
plot_all_data = False
plot_selected_year = False
plot_selected_year_gcf = False
plot_selected_year_with_open_water = True

# Read the CSV file into a DataFrame ######################################################################################

# Path to the CSV file
csv_file_path = f'waterextent_data/{aoi}_extent.csv'

# Read the CSV file into a DataFrame
df = pd.read_csv(csv_file_path)

# Convert the date column to datetime format
df['Date'] = pd.to_datetime(df['Date'])

# convert Water extent (metres squared) to hectares
df['Water extent (ha)'] = df['Area (metres squared)'] / 10000

# Set the 'Date' column as the index
df.set_index('Date', inplace=True)

# Select only the numeric columns for resampling
df = df.select_dtypes(include=['number'])

# Resample the DataFrame to weekly frequency and calculate the mean
#df = df.resample('W').mean()

# Reset the index to have the 'Date' column back as a column
df.reset_index(inplace=True)

#### open water data ######################################################################################################
# read the ../cc_results/gcf_values/binned_gcf_values_2018.csv file
open_water_file_path = f'waterextent_data/open_water_only/{aoi}_extent_open.csv'

# Read the CSV file into a DataFrame
df_open_water = pd.read_csv(open_water_file_path, delimiter=',')

# convert to datetime
df_open_water['Date'] = pd.to_datetime(df_open_water['Date'])

# Filter the DataFrame to include only the selected year
df_yearly = df[df['Date'].dt.year == year]

# convert Water extent (metres squared) to hectares
df_open_water['Water extent (ha)'] = df_open_water['Area (metres squared)'] / 10000

### Filter out the snow dates ################################################################################################

csv_file = f'snow_raster/snow_results/snow_{aoi}.csv'
snow_df = pd.read_csv(csv_file)

# Filter dates to include dates with less than 20% snow cover
filtered_dates = snow_df[snow_df['snow_fraction'] < 0.2]['date'].tolist()


# Filter out snow dates for both open water and wetland water data
df_open_water = df_open_water[df_open_water['Date'].dt.strftime('%Y-%m-%d').isin(filtered_dates)]

df_yearly = df[df['Date'].dt.year == year]
df_yearly = df_yearly[df_yearly['Date'].dt.strftime('%Y-%m-%d').isin(filtered_dates)]

print(df_open_water)
print(df_yearly)

# Function to check if a file's date is in the filtered dates
def is_valid_file(file_path):
    file_date = os.path.basename(file_path).split('_')[3]  # Assuming date is the 4th part of the filename
    return file_date not in filtered_dates

# filter out snow dates for both open water and wetland water data

df_open_water = df_open_water[df_open_water['Date'].dt.strftime('%Y%m%d').isin(filtered_dates) == False]
df_yearly = df_yearly[df_yearly['Date'].dt.strftime('%Y%m%d').isin(filtered_dates) == False]


# plot all data ###########################################################################################################

if plot_all_data == True:
    plt.figure(figsize=(10, 6))
    plt.plot(df['Date'], df['Water extent (ha)'], marker='o', linestyle='-')
    plt.xlabel('Date')
    plt.ylabel('Water Extent (ha)')
    plt.title('Water Extent over Time')
    plt.show()

# plot one year only ######################################################################################################

year = 2024

# Filter the DataFrame to include only the year 2020
df_yearly = df[df['Date'].dt.year == year]

if plot_selected_year == True:

    # Plot the water extent for the year 2020
    plt.figure(figsize=(10, 6))
    plt.scatter(df_yearly['Date'], df_yearly['Water extent (ha)'], marker='o', linestyle='-')
    plt.xlabel('Date')
    plt.ylabel('Water Extent (ha)')
    plt.title(f'Water Extent in {aoi} for {year}')
    plt.show()

# plot GCF and water extent values for the selected year ###################################################################################

year = 2024

# Filter the DataFrame to include only the year 2020
df_yearly = df[df['Date'].dt.year == year]

if plot_selected_year_gcf == True:

    # read the ../cc_results/gcf_values/binned_gcf_values_2018.csv file
    gcf_file_path = f'../results/gcf_values/binned_gcf_values_{year}.csv'

    # Read the CSV file into a DataFrame
    df_gcf = pd.read_csv(gcf_file_path, delimiter=',')

    # convert to datetime
    df_gcf['Date'] = pd.to_datetime(df_gcf['Date'])

    distance_to_plot = '380-400'

    # Create a figure and a set of subplots
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot the water extent for the year given
    ax1.plot(df_yearly['Date'], df_yearly['Water extent (ha)'], marker='o', linestyle='-', color='#3496EC')
    ax1.set_xlabel('Date', fontsize=14)
    ax1.set_ylabel('Water Extent (ha)', fontsize=15)
    ax1.tick_params(axis='y', size=15)
    ax1.tick_params(axis='x', size=15)

    # Create a secondary y-axis
    ax2 = ax1.twinx()
    ax2.scatter(df_gcf['Date'], df_gcf[distance_to_plot], marker='o', color='#3C7F28')
    ax2.set_ylabel('GCF', fontsize=15)
    ax2.tick_params(axis='y', size=15)
    ax2.tick_params(axis='x', size=15)

    plt.title(f'Water Extent and GCF Values in {year}', fontsize=18)
    # set x lim
    #plt.xlim(pd.to_datetime('2019-01-05'), pd.to_datetime('2019-09-01'))
    fig.tight_layout()
    # set legend
    ax1.legend(['Water Extent'], loc='upper left', fontsize=15)
    ax2.legend(['GCF'], loc='upper right', fontsize=15)

    # save
    plt.savefig(f'../results/gcf_values/water_extent_gcf_{year}.png', bbox_inches='tight')

    plt.show()

# wetland water extent plus open water extent ###################################################################################

if plot_selected_year_with_open_water == True:


    # Apply LOESS smoothing
    df_yearly = lowess(df_yearly['Water extent (ha)'], df_yearly['Date'], frac=0.1)
    df_open_water = lowess(df_open_water['Water extent (ha)'], df_open_water['Date'], frac=0.1)

    # Convert the smoothed data back to DataFrame
    df_yearly = pd.DataFrame(df_yearly, columns=['Date', 'Water extent (ha)'])
    df_open_water = pd.DataFrame(df_open_water, columns=['Date', 'Water extent (ha)'])

    # Convert 'Date' column back to datetime
    df_yearly['Date'] = pd.to_datetime(df_yearly['Date'])
    df_open_water['Date'] = pd.to_datetime(df_open_water['Date'])

    # Create a figure and a set of subplots
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot the water extent for the year given
    ax1.plot(df_yearly['Date'], df_yearly['Water extent (ha)'], marker='o', linestyle='-', color='#3496EC', label='Wetland Water Extent')
    ax1.set_xlabel('Date', fontsize=14)
    ax1.set_ylabel('Water Extent (ha)', fontsize=15)
    ax1.tick_params(axis='y', size=15)
    ax1.tick_params(axis='x', size=15)

    ax1.plot(df_open_water['Date'], df_open_water['Water extent (ha)'], marker='o', linestyle='-', color='#3C7F28', label='Open Water Extent')

    plt.title(f'{aoi}: water extent ({year})', fontsize=18)
    # set x lim
    #plt.xlim(pd.to_datetime('2019-01-05'), pd.to_datetime('2019-09-01'))
    fig.tight_layout()
    # set legend
    ax1.legend(loc='upper left', fontsize=15)

    # save
    plt.savefig(f'waterextent_data/water_extent_plots/{aoi}_wetland_water_extent_open_water_{year}.png', bbox_inches='tight')

    plt.show()