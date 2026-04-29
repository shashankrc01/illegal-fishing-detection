import geopandas as gpd

# Load the marine shapefile (it might have multiple files; you're looking for the '.shp')
mpa_gdf = gpd.read_file("data/raw/WDPA_WDOECM_Apr2026_Public_marine_shp-polygons.shp")

# Filter for "no-take" marine protected areas
no_take_mpas = mpa_gdf[mpa_gdf['NO_TAKE'] == 'all']