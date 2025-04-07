import requests

# Read the manifest file
with open(r'C:\Users\abro3569\Downloads/manifest_clms_global_sce_500m_v1_daily_netcdf_latest.txt', 'r') as file:
    links = file.readlines()

# Filter links from 2024
links_2024 = [link.strip() for link in links if "2024" in link]

# Download each file
for link in links_2024:
    response = requests.get(link)
    filename = link.split("/")[-1]
    with open(f"snow_raster/{filename}", 'wb') as f:
        f.write(response.content)
    print(f"Downloaded: {filename}")
