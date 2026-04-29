import pandas as pd

files = ["trawlers.csv", "purse_seines.csv", "fixed_gear.csv", 
         "pole_and_line.csv", "trollers.csv", "drifting_longlines.csv"]

dfs = []
for f in files:
    try:
        temp = pd.read_csv(f"data/raw/{f}")
        temp = temp[temp['speed'].between(0, 30)]
        dfs.append(temp)
        print(f"{f}: {temp['mmsi'].nunique()} unique vessels")
    except FileNotFoundError:
        print(f"{f} not found yet")

if dfs:
    df_combined = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal unique vessels: {df_combined['mmsi'].nunique()}")
else:
    print("No files loaded – download more from GFW portal.")