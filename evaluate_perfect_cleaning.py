import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from catboost import CatBoostRegressor

def decode_geohash(geohash):
    base32 = '0123456789bcdefghjkmnpqrstuvwxyz'
    lat_interval = (-90.0, 90.0)
    lon_interval = (-180.0, 180.0)
    is_even = True
    for char in geohash:
        val = base32.index(char)
        for i in range(4, -1, -1):
            bit = (val >> i) & 1
            if is_even:
                mid = (lon_interval[0] + lon_interval[1]) / 2
                if bit == 1:
                    lon_interval = (mid, lon_interval[1])
                else:
                    lon_interval = (lon_interval[0], mid)
            else:
                mid = (lat_interval[0] + lat_interval[1]) / 2
                if bit == 1:
                    lat_interval = (mid, lat_interval[1])
                else:
                    lat_interval = (lat_interval[0], mid)
            is_even = not is_even
    lat = (lat_interval[0] + lat_interval[1]) / 2
    lon = (lon_interval[0] + lon_interval[1]) / 2
    return lat, lon

# Load data
script_dir = os.path.dirname(os.path.abspath(__name__)) if '__file__' not in globals() else os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(script_dir, "dataset", "train.csv")
train = pd.read_csv(train_path)

print("Decoding Geohashes...")
train_coords = train['geohash'].apply(decode_geohash)
train['latitude'] = [c[0] for c in train_coords]
train['longitude'] = [c[1] for c in train_coords]

print("Engineering Time Features...")
train['timestamp_dt'] = pd.to_datetime(train['timestamp'], format='%H:%M')
train['hour'] = train['timestamp_dt'].dt.hour
train['minute'] = train['timestamp_dt'].dt.minute
train['time_fraction'] = train['hour'] + train['minute'] / 60.0
train['sin_time'] = np.sin(2 * np.pi * train['time_fraction'] / 24.0)
train['cos_time'] = np.cos(2 * np.pi * train['time_fraction'] / 24.0)
train['is_peak'] = train['hour'].apply(lambda x: 1 if 7 <= x <= 10 or 17 <= x <= 20 else 0)

print("--- Perfect Data Cleaning & Imputation ---")

# 1. Impute RoadType based on NumberofLanes & LargeVehicles
# Lane-vehicle rules:
# - lanes in [2, 4, 5] and LargeVehicles == 'Allowed' -> 'Highway'
# - lanes == 2 and LargeVehicles == 'Not Allowed' -> 'Residential'
# - Otherwise -> 'Residential' (the overall mode)
def impute_road_type(row):
    if pd.isna(row['RoadType']):
        if row['NumberofLanes'] in [2, 4, 5] and row['LargeVehicles'] == 'Allowed':
            return 'Highway'
        elif row['NumberofLanes'] == 2 and row['LargeVehicles'] == 'Not Allowed':
            return 'Residential'
        else:
            return 'Residential'
    return row['RoadType']

train['RoadType'] = train.apply(impute_road_type, axis=1)

# 2. Impute Weather based on Temperature boundaries
# - Snowy: T < 7.0
# - Rainy: 7.0 <= T < 14.0
# - Foggy: 14.0 <= T < 19.0
# - Sunny: T >= 19.0
def impute_weather(row):
    if pd.isna(row['Weather']):
        if not pd.isna(row['Temperature']):
            t = row['Temperature']
            if t < 7.0:
                return 'Snowy'
            elif t < 14.0:
                return 'Rainy'
            elif t < 19.0:
                return 'Foggy'
            else:
                return 'Sunny'
    return row['Weather']

train['Weather'] = train.apply(impute_weather, axis=1)

# 3. For the remaining rows where Weather is missing (and Temperature was also missing),
# impute Weather with the mode of Weather for that hour.
weather_hourly_mode = train.groupby('hour')['Weather'].apply(lambda x: x.mode()[0] if not x.dropna().empty else 'Sunny').to_dict()
train['Weather'] = train.apply(lambda r: weather_hourly_mode[r['hour']] if pd.isna(r['Weather']) else r['Weather'], axis=1)

# 4. Impute Temperature based on Weather and hour
# Group by Weather and hour to find medians
temp_medians = train.groupby(['Weather', 'hour'])['Temperature'].median().to_dict()
# Overall weather medians just in case
temp_weather_medians = train.groupby('Weather')['Temperature'].median().to_dict()
# Overall hourly medians just in case
temp_hourly_medians = train.groupby('hour')['Temperature'].median().to_dict()

def impute_temp(row):
    if pd.isna(row['Temperature']):
        key = (row['Weather'], row['hour'])
        if key in temp_medians and not pd.isna(temp_medians[key]):
            return temp_medians[key]
        elif row['Weather'] in temp_weather_medians:
            return temp_weather_medians[row['Weather']]
        else:
            return temp_hourly_medians.get(row['hour'], train['Temperature'].median())
    return row['Temperature']

train['Temperature'] = train.apply(impute_temp, axis=1)

# Impute LargeVehicles and Landmarks (though they have 0 missing in train)
train['LargeVehicles'] = train['LargeVehicles'].fillna("Not Allowed")
train['Landmarks'] = train['Landmarks'].fillna("No")

cat_cols = ['geohash', 'RoadType', 'LargeVehicles', 'Landmarks', 'Weather']

# Split train/val
train_split = train[train['day'] == 48].copy()
val_split = train[train['day'] == 49].copy()

print(f"Train split (Day 48) shape: {train_split.shape}")
print(f"Validation split (Day 49) shape: {val_split.shape}")

drop_cols = ['timestamp', 'timestamp_dt', 'demand', 'Index']

X_train = train_split.drop(drop_cols, axis=1)
y_train = train_split['demand']

X_val = val_split.drop(drop_cols, axis=1)
y_val = val_split['demand']

# --- Model Validation ---
print("\nEvaluating CatBoost Regressor...")
X_train_cb = X_train.copy()
X_val_cb = X_val.copy()
for col in cat_cols:
    X_train_cb[col] = X_train_cb[col].astype(str)
    X_val_cb[col] = X_val_cb[col].astype(str)
    
cb = CatBoostRegressor(
    depth=6,
    learning_rate=0.03,
    iterations=600,
    cat_features=cat_cols,
    random_state=42,
    verbose=0
)
cb.fit(X_train_cb, y_train)
preds_cb = cb.predict(X_val_cb)

r2_cb = r2_score(y_val, preds_cb)
rmse_cb = np.sqrt(mean_squared_error(y_val, preds_cb))
print(f"CatBoost validation R^2: {r2_cb:.4f}, RMSE: {rmse_cb:.4f}")

print("\nEvaluating Random Forest Regressor...")
X_train_rf = X_train.copy()
X_val_rf = X_val.copy()

for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([X_train_rf[col], X_val_rf[col]], axis=0).astype(str)
    le.fit(combined)
    X_train_rf[col] = le.transform(X_train_rf[col].astype(str))
    X_val_rf[col] = le.transform(X_val_rf[col].astype(str))
    
rf = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    verbose=0
)
rf.fit(X_train_rf, y_train)
preds_rf = rf.predict(X_val_rf)

r2_rf = r2_score(y_val, preds_rf)
rmse_rf = np.sqrt(mean_squared_error(y_val, preds_rf))
print(f"Random Forest validation R^2: {r2_rf:.4f}, RMSE: {rmse_rf:.4f}")

print("\nEvaluating 50/50 Ensemble Blend...")
preds_blend = 0.5 * preds_cb + 0.5 * preds_rf
preds_blend = np.clip(preds_blend, 0.0, 1.0)

r2_blend = r2_score(y_val, preds_blend)
rmse_blend = np.sqrt(mean_squared_error(y_val, preds_blend))
print(f"Ensemble validation R^2: {r2_blend:.4f}, RMSE: {rmse_blend:.4f}")

summary_df = pd.DataFrame({
    'Model': ['CatBoost', 'Random Forest', '50/50 Ensemble Blend'],
    'Validation R^2': [r2_cb, r2_rf, r2_blend],
    'Validation RMSE': [rmse_cb, rmse_rf, rmse_blend]
})
print("\n" + "="*50)
print("             ACCURACY WITH PERFECT CLEANING")
print("="*50)
print(summary_df.to_string(index=False))
print("="*50)
