import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle

# Load waste dataset
try:
    waste_df = pd.read_csv('boralasgamuwa_2012-2018 (1).csv')
except FileNotFoundError:
    print("Error: 'daily_solid_waste.csv' not found in the current directory.")
    exit(1)

# Validate required columns
required_cols = ['ticket_date', 'net_weight_kg', 'area', 'waste_type']
if not all(col in waste_df.columns for col in required_cols):
    print(f"Error: Dataset must contain columns: {required_cols}")
    exit(1)

# Preprocess data
waste_df['ticket_date'] = pd.to_datetime(waste_df['ticket_date'], errors='coerce')
waste_df['net_weight_kg'] = pd.to_numeric(waste_df['net_weight_kg'], errors='coerce')
waste_df = waste_df.dropna(subset=['ticket_date', 'net_weight_kg', 'area', 'waste_type'])

if waste_df.empty:
    print("Error: No valid data after preprocessing. Check dataset for missing or invalid values.")
    exit(1)

# Feature engineering
waste_df['day_of_week'] = waste_df['ticket_date'].dt.dayofweek
waste_df['month'] = waste_df['ticket_date'].dt.month
le_area = LabelEncoder()
le_waste_type = LabelEncoder()
waste_df['area_encoded'] = le_area.fit_transform(waste_df['area'])
waste_df['waste_type_encoded'] = le_waste_type.fit_transform(waste_df['waste_type'])

# Train Random Forest
features = ['area_encoded', 'waste_type_encoded', 'day_of_week', 'month']
X = waste_df[features]
y = waste_df['net_weight_kg']
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model and preprocessors
try:
    with open('Model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('Preprocessor.pkl', 'wb') as f:
        pickle.dump({'le_area': le_area, 'le_waste_type': le_waste_type}, f)
    print("Success: Model.pkl and Preprocessor.pkl saved in D:\SmartWasteRoute")
except Exception as e:
    print(f"Error saving files: {str(e)}")
    exit(1)