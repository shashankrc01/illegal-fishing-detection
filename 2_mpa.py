import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import os

gear_files = [
    "trawlers.csv",
    "purse_seines.csv",
    "fixed_gear.csv",
    "pole_and_line.csv",
    "trollers.csv",
    "drifting_longlines.csv",
    "unknown.csv"
]

dfs = []
for f in gear_files:
    path = os.path.join("data/raw", f)
    if not os.path.exists(path):
        print(f"Warning: {path} not found – skipping")
        continue
    df_temp = pd.read_csv(path)
    # Filter plausible speeds (0‑30 knots)
    df_temp = df_temp[df_temp['speed'].between(0, 30)]
    dfs.append(df_temp)
    print(f"Loaded {f}: {len(df_temp)} rows, {df_temp['mmsi'].nunique()} vessels")

if not dfs:
    raise FileNotFoundError("No CSV files found in data/raw/")

df_all = pd.concat(dfs, ignore_index=True)
print(f"\nCombined data: {len(df_all)} rows, {df_all['mmsi'].nunique()} vessels")

fishing_mask = df_all['is_fishing'] >= 0.5
fishing_points = df_all[fishing_mask].copy()
print(f"\nFishing points (is_fishing >= 0.5): {len(fishing_points)}")

if len(fishing_points) == 0:
    raise ValueError("No fishing points found. Check 'is_fishing' column values.")

# Create GeoDataFrame of fishing points
gdf_fish = gpd.GeoDataFrame(
    fishing_points,
    geometry=gpd.points_from_xy(fishing_points.lon, fishing_points.lat),
    crs="EPSG:4326"
)

shp_path = "data/raw/WDPA_WDOECM_Apr2026_Public_marine_shp-polygons.shp"
if not os.path.exists(shp_path):
    raise FileNotFoundError(f"MPA shapefile not found at {shp_path}")

mpa_gdf = gpd.read_file(shp_path)
print(f"\nMPA shapefile loaded: {len(mpa_gdf)} polygons")

# Broader filter: IUCN categories I-V (strict to managed)
highly_protected = mpa_gdf[mpa_gdf['IUCN_CAT'].isin(['Ia', 'Ib', 'II', 'III', 'IV'])]
print(f"Highly protected MPAs (IUCN I-IV): {len(highly_protected)}")

if len(highly_protected) == 0:
    # Fallback to NO_TAKE='All' if IUCN filter empty
    print("No MPAs with IUCN I-IV. Falling back to NO_TAKE='All'.")
    highly_protected = mpa_gdf[mpa_gdf['NO_TAKE'] == 'All']
    print(f"No‑take MPAs: {len(highly_protected)}")

if len(highly_protected) == 0:
    raise ValueError("No suitable MPAs found. Check shapefile attributes.")

# Ensure CRS matches (both EPSG:4326)
if highly_protected.crs != "EPSG:4326":
    highly_protected = highly_protected.to_crs("EPSG:4326")

print("\nPerforming spatial join (this may take a moment)...")
joined = gpd.sjoin(gdf_fish, highly_protected, how='left', predicate='within')

# Remove duplicate indices (a point inside multiple MPAs would produce multiple rows)
joined = joined[~joined.index.duplicated(keep='first')]

# Mark illegal points (those that found an MPA)
joined['illegal'] = joined['index_right'].notna()
print(f"Points inside MPAs: {joined['illegal'].sum()} out of {len(joined)}")

# Sanity check: lengths must match fishing_mask sum
n_fishing = fishing_mask.sum()
if len(joined) != n_fishing:
    raise ValueError(f"Mismatch: joined rows ({len(joined)}) vs fishing points ({n_fishing})")

# Initially all false
df_all['illegal_point'] = False
# Assign only to the fishing point rows
df_all.loc[fishing_mask, 'illegal_point'] = joined['illegal'].values

illegal_vessels = df_all.groupby('mmsi')['illegal_point'].any().reset_index()
illegal_vessels.columns = ['mmsi', 'is_illegal']
print(f"\nNumber of vessels with illegal activity: {illegal_vessels['is_illegal'].sum()}")
print(illegal_vessels.head(10))

output_vessel_path = "data/processed/vessel_illegal_labels.csv"
os.makedirs("data/processed", exist_ok=True)
illegal_vessels.to_csv(output_vessel_path, index=False)
print(f"\nVessel labels saved to {output_vessel_path}")