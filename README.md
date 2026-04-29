# Illegal Fishing Vessel Detection – A Learning Prototype

## Overview

This project explores whether machine learning can identify illegal fishing vessels using only their Automatic Identification System (AIS) movement patterns. The target was not “fishing” (which is often legal) but fishing inside highly protected Marine Protected Areas (MPAs) – a proxy for Illegal, Unreported, and Unregulated (IUU) fishing. I built an end‑to‑end pipeline: loading AIS data, engineering movement features, labeling vessels via spatial join with MPA boundaries, and training an XGBoost classifier. The work was intended as a learning exercise to understand real‑world ML challenges (class imbalance, geospatial data, feature engineering) rather than a production system.

## Data

I used the Global Fishing Watch (GFW) “Anonymized AIS training data” – seven CSV files containing AIS point data for 354 unique vessels (trawlers, longliners, purse seiners, etc.). The dataset includes columns like speed, course, latitude, longitude, and a pre‑computed is_fishing label. I filtered speed to 0‑30 knots and aggregated point‑level data into vessel‑level features: mean speed, speed standard deviation, loitering ratio (time spent <2 knots), mean course change, mean distance to shore, and mean distance to port.

## Label Generation

The dataset does not provide an “illegal” label. To create one, I downloaded the World Database on Protected Areas (WDPA) marine shapefile, filtered for highly protected MPAs (IUCN categories I‑IV), and performed a spatial join: any fishing point (is_fishing ≥ 0.5) that fell inside such an MPA was marked “illegal”. A vessel was labelled illegal if it had at least one such point. This produced 11 illegal vessels out of 354 – an extreme imbalance but a realistic proxy.

## Model & Results

I trained an XGBoost classifier with scale_pos_weight to handle imbalance. On a stratified 80/20 split (71 test vessels, 2 illegal), the model achieved:

- ROC‑AUC = 0.877
- Illegal class recall = 0.50 (1 of 2 caught)
- Illegal class precision = 0.50
- Overall accuracy = 97% (misleading due to imbalance)

Feature importance ranked mean_dist_shore highest, followed by speed variability, max speed, and course change.

## Where the Project Fails (And Why That’s Valuable)

The main limitation is sample size only 354 vessels, with just 11 positives. A production‑ready IUU detection system would require hundreds or thousands of illegal examples from multiple regions and time periods. With such a small positive class, the model likely memorised patterns specific to those few vessels and will not generalise to unseen fleets. Moreover, the AIS dataset itself is a curated sample; it does not represent global fishing activity.

This prototype is a solid foundation. With a larger dataset (e.g., the full GFW training data containing thousands of vessels) the exact same code would produce a much more reliable model.