import pandas as pd
import pytz
import numpy as np
from datetime import datetime, date
import os

# ────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────
CSV_PATH = "master_parking_sessions.csv"
MIN_DATE = date(2025, 7, 1)
LONG_STAY_THRESHOLD_H = 24

# Output files
OVERALL_DAILY_FILE = 'overall_daily_metrics.csv'
DAILY_PROP_FILE = 'daily_per_property_metrics.csv'
DAILY_VEH_CLASS_FILE = 'daily_vehicle_class_metrics.csv'
DAILY_VEH_TYPE_FILE = 'daily_vehicle_type_metrics.csv'
DAILY_VEH_MAKE_FILE = 'daily_vehicle_make_metrics.csv'  # NEW
DURATION_SUMMARIES = {
    'propertyType': 'duration_stats_by_propertyType.csv',
    'geography': 'duration_stats_by_geography.csv',
    'vehicleClass': 'duration_stats_by_vehicleClass.csv',
    'vehicleType': 'duration_stats_by_vehicleType.csv',
    'vehicleMake': 'duration_stats_by_vehicleMake.csv'  # NEW
}

# ────────────────────────────────────────────────
# LOAD & PARSE
# ────────────────────────────────────────────────
print("Loading CSV...")
df = pd.read_csv(CSV_PATH, low_memory=False)

print("Parsing dates...")
df['arrivedAt'] = pd.to_datetime(df['arrivedAt'], format='ISO8601', utc=True, errors='coerce')
df['departedAt'] = pd.to_datetime(df['departedAt'], format='ISO8601', utc=True, errors='coerce')

print(f"NaT arrivedAt: {df['arrivedAt'].isna().sum()}")
print(f"NaT departedAt: {df['departedAt'].isna().sum()}")

# ────────────────────────────────────────────────
# LOCAL TIME & FILTER
# ────────────────────────────────────────────────
def to_local(row):
    if pd.isna(row['arrivedAt']):
        return pd.NaT
    try:
        tz = pytz.timezone(row['propertyTimezone'])
        return row['arrivedAt'].astimezone(tz)
    except:
        return row['arrivedAt']

print("\nConverting to local time...")
df['arrivedAt_local'] = df.apply(to_local, axis=1)
df['arrivedAt_local'] = pd.to_datetime(df['arrivedAt_local'], utc=True, errors='coerce')
df['date_local'] = df['arrivedAt_local'].dt.date

print(f"\nFiltering ≥ {MIN_DATE}...")
df = df[df['date_local'] >= MIN_DATE].copy()
if df.empty:
    print("No data after filter. Exiting.")
    exit()

# ────────────────────────────────────────────────
# GEOGRAPHY
# ────────────────────────────────────────────────
def infer_geography(tz_str):
    tz_str = str(tz_str).strip().lower()
    if 'new_york' in tz_str or 'eastern' in tz_str or 'detroit' in tz_str or 'toronto' in tz_str:
        return 'East'
    if 'chicago' in tz_str or 'central' in tz_str or 'houston' in tz_str or 'dallas' in tz_str:
        return 'Central/South'
    if 'los_angeles' in tz_str or 'pacific' in tz_str or 'seattle' in tz_str:
        return 'West'
    if 'denver' in tz_str or 'mountain' in tz_str:
        return 'Mountain'
    return 'Other'

df['geography'] = df['propertyTimezone'].apply(infer_geography)

# ────────────────────────────────────────────────
# PROPERTY START DATES
# ────────────────────────────────────────────────
prop_start = df.groupby('propertyID')['date_local'].min().to_dict()
print(f"\nUnique properties: {len(prop_start)}")

# ────────────────────────────────────────────────
# INCREMENTAL CHECK
# ────────────────────────────────────────────────
existing_daily = pd.DataFrame()
existing_max_date = MIN_DATE - np.timedelta64(1, 'D')
if os.path.exists(DAILY_PROP_FILE):
    existing_daily = pd.read_csv(DAILY_PROP_FILE, parse_dates=['date_local'])
    existing_max_date = pd.to_datetime(existing_daily['date_local']).max().date()

new_min_date = max(existing_max_date + np.timedelta64(1, 'D'), MIN_DATE)
new_df = df[df['date_local'] >= new_min_date].copy()

print(f"\nExisting max date: {existing_max_date}")
print(f"Processing new data from {new_min_date} ({len(new_df)} rows)")

if new_df.empty:
    print("No new data. Exiting.")
    exit()

# ────────────────────────────────────────────────
# 1. DAILY PER-PROPERTY
# ────────────────────────────────────────────────
print("\nBuilding daily per-property stats...")
new_daily_prop = new_df.groupby(['date_local', 'propertyID']).agg({
    'totalSpaces': 'first',
    'propertyType': 'first',
    'geography': 'first',
    'arrivedAt_local': 'count',
    'parkingDurationHours': ['mean', 'median', lambda x: (x > LONG_STAY_THRESHOLD_H).mean() * 100]
}).reset_index()

new_daily_prop.columns = [
    'date_local', 'propertyID', 'totalSpaces', 'propertyType', 'geography',
    'session_count', 'avg_duration_h', 'median_duration_h', 'pct_long_stay'
]

new_daily_prop['turnover'] = new_daily_prop['session_count'] / new_daily_prop['totalSpaces'].replace(0, np.nan)
new_daily_prop['pai'] = new_daily_prop['turnover'] * 100

daily_prop = pd.concat([existing_daily, new_daily_prop], ignore_index=True) if not existing_daily.empty else new_daily_prop

# ────────────────────────────────────────────────
# 2. DAILY VEHICLE CLASS METRICS
# ────────────────────────────────────────────────
print("\nBuilding daily vehicle class metrics...")
new_veh_class = new_df.groupby(['date_local', 'vehicleClass', 'propertyType', 'geography']).agg({
    'totalSpaces': 'sum',
    'arrivedAt_local': 'count',
    'parkingDurationHours': 'mean'
}).reset_index()

new_veh_class.rename(columns={
    'arrivedAt_local': 'session_count',
    'parkingDurationHours': 'avg_duration_h'
}, inplace=True)

new_veh_class['turnover'] = new_veh_class['session_count'] / new_veh_class['totalSpaces'].replace(0, np.nan)
new_veh_class['pai'] = new_veh_class['turnover'] * 100

existing_veh_class = pd.DataFrame()
if os.path.exists(DAILY_VEH_CLASS_FILE):
    existing_veh_class = pd.read_csv(DAILY_VEH_CLASS_FILE, parse_dates=['date_local'])

daily_veh_class = pd.concat([existing_veh_class, new_veh_class], ignore_index=True) if not existing_veh_class.empty else new_veh_class

# ────────────────────────────────────────────────
# 3. DAILY VEHICLE TYPE METRICS
# ────────────────────────────────────────────────
print("\nBuilding daily vehicle type metrics...")
new_veh_type = new_df.groupby(['date_local', 'vehicleType', 'propertyType', 'geography']).agg({
    'totalSpaces': 'sum',
    'arrivedAt_local': 'count',
    'parkingDurationHours': 'mean'
}).reset_index()

new_veh_type.rename(columns={
    'arrivedAt_local': 'session_count',
    'parkingDurationHours': 'avg_duration_h'
}, inplace=True)

new_veh_type['turnover'] = new_veh_type['session_count'] / new_veh_type['totalSpaces'].replace(0, np.nan)
new_veh_type['pai'] = new_veh_type['turnover'] * 100

existing_veh_type = pd.DataFrame()
if os.path.exists(DAILY_VEH_TYPE_FILE):
    existing_veh_type = pd.read_csv(DAILY_VEH_TYPE_FILE, parse_dates=['date_local'])

daily_veh_type = pd.concat([existing_veh_type, new_veh_type], ignore_index=True) if not existing_veh_type.empty else new_veh_type

# ────────────────────────────────────────────────
# 4. NEW: DAILY VEHICLE MAKE METRICS
# ────────────────────────────────────────────────
print("\nBuilding daily vehicle make metrics...")
new_veh_make = new_df.groupby(['date_local', 'vehicleMake', 'propertyType', 'geography']).agg({
    'totalSpaces': 'sum',
    'arrivedAt_local': 'count',
    'parkingDurationHours': 'mean'
}).reset_index()

new_veh_make.rename(columns={
    'arrivedAt_local': 'session_count',
    'parkingDurationHours': 'avg_duration_h'
}, inplace=True)

new_veh_make['turnover'] = new_veh_make['session_count'] / new_veh_make['totalSpaces'].replace(0, np.nan)
new_veh_make['pai'] = new_veh_make['turnover'] * 100

existing_veh_make = pd.DataFrame()
if os.path.exists(DAILY_VEH_MAKE_FILE):
    existing_veh_make = pd.read_csv(DAILY_VEH_MAKE_FILE, parse_dates=['date_local'])

daily_veh_make = pd.concat([existing_veh_make, new_veh_make], ignore_index=True) if not existing_veh_make.empty else new_veh_make

# ────────────────────────────────────────────────
# OVERALL DAILY METRICS
# ────────────────────────────────────────────────
existing_overall = pd.DataFrame()
if os.path.exists(OVERALL_DAILY_FILE):
    existing_overall = pd.read_csv(OVERALL_DAILY_FILE, parse_dates=['date'])

print("\nComputing overall daily metrics...")
new_dates = pd.date_range(new_min_date, new_df['date_local'].max())
new_overall = []
for d in new_dates:
    day = new_daily_prop[new_daily_prop['date_local'] == d.date()]
    if day.empty:
        new_overall.append({'date': d.date(), 'coverage': 0.0, 'turnover': np.nan, 'pai': np.nan,
                            'avg_duration_h': np.nan, 'sessions': 0, 'active_spaces': 0})
        continue
    expected = [pid for pid, s in prop_start.items() if s <= d.date()]
    active = day['propertyID'].unique()
    coverage = len(active) / len(expected) if expected else 0.0
    tot_spaces = day['totalSpaces'].sum()
    tot_sessions = day['session_count'].sum()
    turnover = tot_sessions / tot_spaces if tot_spaces > 0 else np.nan
    pai = turnover * 100 if not np.isnan(turnover) else np.nan
    avg_dur = (day['session_count'] * day['avg_duration_h']).sum() / tot_sessions if tot_sessions > 0 else np.nan
    new_overall.append({
        'date': d.date(),
        'coverage': coverage,
        'turnover': turnover,
        'pai': pai,
        'avg_duration_h': avg_dur,
        'sessions': tot_sessions,
        'active_spaces': tot_spaces
    })
new_overall_df = pd.DataFrame(new_overall)
overall_df = pd.concat([existing_overall, new_overall_df], ignore_index=True) if not existing_overall.empty else new_overall_df

# ────────────────────────────────────────────────
# DURATION BREAKDOWNS
# ────────────────────────────────────────────────
print("\nUpdating duration breakdowns...")
breakdown_groups = ['propertyType', 'geography', 'vehicleClass', 'vehicleType', 'vehicleMake']  # Added vehicleMake
duration_summaries = {}
for group in breakdown_groups:
    if group not in df.columns:
        print(f"Skipping {group} — column missing")
        continue
    stats = df.groupby(group)['parkingDurationHours'].agg([
        'count', 'mean', 'median', 'std',
        lambda x: x.quantile(0.75),
        lambda x: x.quantile(0.90),
        lambda x: (x > LONG_STAY_THRESHOLD_H).mean() * 100
    ]).round(2)
    stats.columns = ['sessions', 'avg_h', 'median_h', 'std_h', 'p75_h', 'p90_h', 'pct_long_stay_%']
    duration_summaries[group] = stats

# ────────────────────────────────────────────────
# SAVE ALL OUTPUTS
# ────────────────────────────────────────────────
overall_df.to_csv(OVERALL_DAILY_FILE, index=False)
print(f"Updated {OVERALL_DAILY_FILE}")

daily_prop.to_csv(DAILY_PROP_FILE, index=False)
print(f"Updated {DAILY_PROP_FILE}")

daily_veh_class.to_csv(DAILY_VEH_CLASS_FILE, index=False)
print(f"Updated {DAILY_VEH_CLASS_FILE}")

daily_veh_type.to_csv(DAILY_VEH_TYPE_FILE, index=False)
print(f"Updated {DAILY_VEH_TYPE_FILE}")

daily_veh_make.to_csv(DAILY_VEH_MAKE_FILE, index=False)
print(f"Updated {DAILY_VEH_MAKE_FILE}")

for group, stats in duration_summaries.items():
    stats.to_csv(DURATION_SUMMARIES[group])
    print(f"Updated {DURATION_SUMMARIES[group]}")

print("\nScript finished successfully.")
