import time
import geetools
import ee

### Define parameters ###
area_name = 'Tavvavuoma'
ORBIT_PASS = 'DESCENDING'
START_DATE = '2024-01-01'
END_DATE = '2024-12-31'

# For monthly composite export only
START_YEAR = 2020
END_YEAR = 2021

# Define your bounding box for areas of interest
def get_area_of_interest(area_name):
    """
    Define the area of interest based on the provided area name.

    Args:
        area_name (str): Name of the area of interest.

    Returns:
        ee.Geometry: The bounding box geometry for the specified area.
    """
    areas_of_interest = {

        'Farnebofjarden': ee.Geometry.Polygon(
            [[[16.64640602771607, 60.0337779207145], [17.018837808717933, 60.0337779207145],
              [17.018837808717933, 60.33959057664384], [16.64640602771607, 60.33959057664384], ]]),
        'Lough_erne': ee.Geometry.Polygon(
            [[[-7.632520304999957, 54.12009783600007], [-7.269607505999943, 54.12009783600007],
              [-7.269607505999943, 54.298014841000054], [-7.632520304999957, 54.298014841000054],]]),
        'Annsjon': ee.Geometry.Polygon(
            [[[12.351861609825505, 63.21007978285576], [12.700696724474312, 63.21007978285576],
              [12.700696724474312, 63.324788711829626], [12.351861609825505, 63.324788711829626],]]),
        'Camargue': ee.Geometry.Polygon(
            [[[3.9563732473070905, 43.46018578506699], [4.475319704875246, 43.46018578506699],
              [4.475319704875246, 43.67515391199575], [3.9563732473070905, 43.67515391199575]]]),
        "Dombes": ee.Geometry.Polygon(
            [[[4.829435449990232, 45.868114191056144], [5.292987497458617, 45.868114191056144],
              [5.292987497458617, 46.19620577655728], [4.829435449990232, 46.19620577655728]]]),
        "Donauauen": ee.Geometry.Polygon(
            [[[10.037582110132178, 48.42569160684229], [10.433957191732702, 48.42569160684229],
              [10.433957191732702, 48.56631645250894], [10.037582110132178, 48.56631645250894]]]),
        "Gemenc": ee.Geometry.Polygon(
            [[[18.698744356785873, 46.03256380545551], [18.937732398611626, 46.03256380545551],
              [18.937732398611626, 46.375528363162935], [18.698744356785873, 46.375528363162935]]]),
        "Hortobagy": ee.Geometry.Polygon(
            [[[20.625358672140248, 47.40459086468328], [21.204269865868092, 47.40459086468328],
              [21.204269865868092, 47.69156873601087], [20.625358672140248, 47.69156873601087]]]),
        "Kopacki": ee.Geometry.Polygon(
            [[[18.75115667839256, 45.543219574927896], [18.978739482161767, 45.543219574927896],
              [18.978739482161767, 45.76737862297582], [18.75115667839256, 45.76737862297582]]]),
        "Kozyansky": ee.Geometry.Polygon(
            [[[29.146377269124255, 55.37277993390679], [29.54126837884691, 55.37277993390679],
              [29.54126837884691, 55.56905163621262], [29.146377269124255, 55.56905163621262]]]),
        "Lonjsko": ee.Geometry.Polygon(
            [[[16.44953758701905, 45.147202243726994], [17.20413747972683, 45.147202243726994],
              [17.20413747972683, 45.575530202063256], [16.44953758701905, 45.575530202063256]]]),
        "Lubana": ee.Geometry.Polygon(
            [[[26.696163316000025, 56.65174215900004], [27.10541573300003, 56.65174215900004],
              [27.10541573300003, 57.02934521700007], [26.696163316000025, 57.02934521700007]]]),
        "Martimoaapa": ee.Geometry.Polygon(
            [[[24.95310209545387, 65.76966762162998], [25.310152910879562, 65.76966762162998],
              [25.310152910879562, 65.90917980420147], [24.95310209545387, 65.90917980420147]]]),
        "Muraka": ee.Geometry.Polygon(
            [[[26.94912091656201, 59.04507835488177], [27.267444862012624, 59.04507835488177],
              [27.267444862012624, 59.2482277652207], [26.94912091656201, 59.2482277652207]]]),
        "Osveiski": ee.Geometry.Polygon(
            [[[27.925797765390772, 56.00778501875083], [28.439804978358286, 56.00778501875083],
              [28.439804978358286, 56.17209199322108], [27.925797765390772, 56.17209199322108]]]),
        "Ovre_forra": ee.Geometry.Polygon(
            [[[11.453601155000058, 63.54869982000008], [11.787708741000074, 63.54869982000008],
              [11.787708741000074, 63.659905079000055], [11.453601155000058, 63.659905079000055]]]),
        "Patvinsuo": ee.Geometry.Polygon(
            [[[30.564555887289277, 63.0085487887297], [30.964078568786395, 63.0085487887297],
              [30.964078568786395, 63.174285232898455], [30.564555887289277, 63.174285232898455]]]),
        "Poleski": ee.Geometry.Polygon(
            [[[23.037228347165367, 51.32610928150217], [23.351457127891734, 51.32610928150217],
              [23.351457127891734, 51.49929976145846], [23.037228347165367, 51.49929976145846]]]),
        "Ronas": ee.Geometry.Polygon(
            [[[-1.555753592999963, 60.50955762700005], [-1.3388538249999442, 60.50955762700005],
              [-1.3388538249999442, 60.59459415300006], [-1.555753592999963, 60.59459415300006]]]),
        "Scarpe": ee.Geometry.Polygon(
            [[[3.113751061632553, 50.36310065984228], [3.6736833634037955, 50.36310065984228],
              [3.6736833634037955, 50.53371171627815], [3.113751061632553, 50.53371171627815]]]),
        "Soomaa": ee.Geometry.Polygon(
            [[[24.88743990561937, 58.322646169118286], [25.349437473746587, 58.322646169118286],
              [25.349437473746587, 58.57447726394782], [24.88743990561937, 58.57447726394782]]]),
        "Syra": ee.Geometry.Polygon(
            [[[27.116646682491606, 51.447775119046376], [27.307464399532194, 51.447775119046376],
              [27.307464399532194, 51.582081263160774], [27.116646682491606, 51.582081263160774]]]),
        "Teici": ee.Geometry.Polygon(
            [[[26.308725505355657, 56.44714896320349], [26.629484489490878, 56.44714896320349],
              [26.629484489490878, 56.719449735862355], [26.308725505355657, 56.719449735862355]]]),
        "Tisza": ee.Geometry.Polygon(
            [[[21.27832847789894, 48.01004189546167], [22.839868874662482, 48.01004189546167],
              [22.839868874662482, 48.42568751729705], [21.27832847789894, 48.42568751729705]]]),
        "Unterer": ee.Geometry.Polygon(
            [[[5.945570515286464, 51.52860406881798], [6.711086430731885, 51.52860406881798],
              [6.711086430731885, 51.86513980929485], [5.945570515286464, 51.86513980929485]]]),
        "Vildmosse": ee.Geometry.Polygon(
            [[[10.137497101901257, 56.8122400001961], [10.269650062626706, 56.8122400001961],
              [10.269650062626706, 56.9532089973563], [10.137497101901257, 56.9532089973563]]]),
        "Shatsk": ee.Geometry.Polygon(
            [[[23.616356730009358, 51.4222417572046], [24.046074708885378, 51.4222417572046],
              [24.046074708885378, 51.603195717814174], [23.616356730009358, 51.603195717814174]]]),
        "Prypiat": ee.Geometry.Polygon(
            [[[24.58288139, 51.70272424000002], [26.01708458767594, 51.70272424000002],
              [26.01708458767594, 51.95005903029996], [24.58288139, 51.95005903029996]]]),
        "Helge": ee.Geometry.Polygon(
            [[[14.068034007763288, 55.85561234963029], [14.265849302303536, 55.85561234963029],
              [14.265849302303536, 56.1001022452225], [14.068034007763288, 56.1001022452225]]]),
        "Berezinsky": ee.Geometry.Polygon(
            [[[28.11627570651872, 54.4583388642399], [28.55683398252674, 54.4583388642399],
              [28.55683398252674, 54.988145101788064], [28.11627570651872, 54.988145101788064]]]),
        "Koitelainen": ee.Geometry.Polygon(
            [[[26.812549056084404, 67.60752937968802], [27.69283204229325, 67.60752937968802],
              [27.69283204229325, 67.91064443853494], [26.812549056084404, 67.91064443853494]]]),
        "Lataseno": ee.Geometry.Polygon(
            [[[22.126130271407543, 68.45269167030128], [22.554864254791035, 68.45269167030128],
              [22.554864254791035, 68.86228066066285], [22.126130271407543, 68.86228066066285]]]),
        "Alam": ee.Geometry.Polygon(
            [[[25.83215571353227, 58.34616134882249], [26.50957765041377, 58.34616134882249],
              [26.50957765041377, 58.60556826459138], [25.83215571353227, 58.60556826459138]]]),
        "Tjalmejaure": ee.Geometry.Polygon(
            [[[15.929037249769294, 66.12388574732944], [16.63047688759832, 66.12388574732944],
              [16.63047688759832, 66.36471721972396], [15.929037249769294, 66.36471721972396]]]),
        "Tavvavuoma": ee.Geometry.Polygon(
            [[[20.430993608867993, 68.407783348223], [21.047167990210653, 68.407783348223],
              [21.047167990210653, 68.61873985216249], [20.430993608867993, 68.61873985216249]]])

    }


    return areas_of_interest[area_name]

# Downloads all SAR images for the AOI between the start and end dates
def bulk_export_sar(area_name, include_diff=False):
    """
    Export all SAR images for the given area of interest (AOI) within the specified date range.

    Args:
        area_name (str): Name of the area of interest.
        include_diff (bool): Whether to include the VV-VH difference band.
    """
    start_date = START_DATE
    end_date = END_DATE

    aoi = get_area_of_interest(area_name)

    collection = ee.ImageCollection('COPERNICUS/S1_GRD')\
        .filterDate(start_date, end_date)\
        .filterBounds(aoi)\
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))\
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))\
        .filter(ee.Filter.eq('instrumentMode', 'IW'))\
        .filter(ee.Filter.eq('orbitProperties_pass', ORBIT_PASS))\
        .filter(ee.Filter.eq('resolution', 'H'))\
        .filter(ee.Filter.eq('resolution_meters', 10))\
        .map(lambda img: img.toFloat())  # Ensure all bands are Float32

    print('SAR Collection size:', collection.size().getInfo())

    # Function to export each image in the collection
    def export_image(img):
        """
        Export a single image to Google Drive.

        Args:
            img (ee.Image): The image to export.
        """
        img_id = img.get('system:index').getInfo()  # Get the image ID
        export_description = f'{img_id}'  # Custom name using the image ID

        # Include VV-VH difference band if requested
        if include_diff:
            vv_minus_vh = img.select('VV').subtract(img.select('VH')).rename('VV_VH_diff')
            img = img.addBands(vv_minus_vh)
            bands = ['VV', 'VH', 'VV_VH_diff']
        else:
            bands = ['VV', 'VH']

        task = ee.batch.Export.image.toDrive(
            image=img.select(bands),
            description=export_description,
            folder=f'{area_name}_sar_export',  # Google Drive folder name
            scale=10,
            region=aoi,
            crs='EPSG:4326',
            maxPixels=1e12
        )
        task.start()

    # Export each image in the collection
    image_list = collection.toList(collection.size())
    for i in range(collection.size().getInfo()):
        img = ee.Image(image_list.get(i))
        export_image(img)

# Downloads monthly composite SAR images for the AOI between the start and end years
def bulk_export_monthly_sar(area_name):
    """
    Export monthly composite SAR images for the given area of interest (AOI) between the specified years.

    Args:
        area_name (str): Name of the area of interest.
    """
    start_year = START_YEAR
    end_year = END_YEAR

    aoi = get_area_of_interest(area_name)

    collection = ee.ImageCollection('COPERNICUS/S1_GRD')\
        .filterDate(f'{start_year}-01-01', f'{end_year}-12-31')\
        .filterBounds(aoi)\
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))\
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))\
        .filter(ee.Filter.eq('instrumentMode', 'IW'))\
        .filter(ee.Filter.eq('orbitProperties_pass', ORBIT_PASS))\
        .filter(ee.Filter.eq('resolution', 'H'))\
        .filter(ee.Filter.eq('resolution_meters', 10))

    print('SAR Collection size:', collection.size().getInfo())

    # Create a function to calculate the median of an ImageCollection and set the date property
    def yearly_monthly_composite(image_collection):
        """
        Create monthly composites from the image collection.

        Args:
            image_collection (ee.ImageCollection): The collection of images to process.

        Returns:
            ee.ImageCollection: A collection of monthly composite images.
        """
        def process_year_month(y, m):
            start = ee.Date.fromYMD(y, m, 1)
            end = start.advance(1, 'month')
            composite = image_collection.filterDate(start, end).median().set('system:time_start', start.millis())
            return composite.set('date', start.format('YYYY-MM-dd'))

        # Create a list of years from start_year to end_year
        years = ee.List.sequence(start_year, end_year)

        # Create a list of months from 1 to 12
        months = ee.List.sequence(1, 12)

        # Map over the years and months and apply the process_year_month function
        return ee.ImageCollection.fromImages(
            years.map(lambda y: months.map(lambda m: process_year_month(y, m))).flatten()
        )

    # Apply the yearly_monthly_composite function to create yearly monthly composites
    yearly_monthly_composites = yearly_monthly_composite(collection)

    # Batch export to Google Drive
    geetools.batch.Export.imagecollection.toDrive(
        yearly_monthly_composites,
        f'{area_name}_monthly_sar',
        scale=10,
        dataType="float",
        region=aoi,
        crs='EPSG:4326',
        datePattern='YYYY-MM-dd',
        extra=None,
        verbose=False
    )

def main():
    """
    Main function to set up Google Earth Engine and run the export functions.
    """
    # Set up Google Earth Engine
    ee.Authenticate()
    ee.Initialize()

    # Choose which function to run
    bulk_export_sar(area_name, include_diff=True)
    #bulk_export_monthly_sar(area_name)

if __name__ == "__main__":
    start = time.time()
    main()
    end = time.time()
    total_time = end - start
    print("%s: Total time = %f seconds" % (time.strftime("%Y/%m/%d-%H:%M:%S"), total_time))
