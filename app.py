import warnings
warnings.filterwarnings('ignore')

from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# --- Load Model and Scaler ---
# As per the PDF, we load the MultiOutputRegressor model and the feature scaler.
try:
    # [cite_start]model: A MultiOutputRegressor instance wrapping an XGBRegressor [cite: 14]
    model = joblib.load('xgboost_model.pkl')
    # [cite_start]scaler: A ColumnTransformer for preprocessing [cite: 16]
    scaler = joblib.load('feature_scaler.pkl')
except FileNotFoundError as e:
    print(f"Error loading model files: {e}. Make sure 'xgboost_models.pkl' and 'feature_scaler.pkl' are in the same directory.")
    model = None
    scaler = None
except Exception as e:
    print(f"An unexpected error occurred while loading files: {e}")
    model = None
    scaler = None

# --- Define Feature and Target Lists ---
# [cite_start]feature_cols: The exact list of raw input features the model expects, in order. [cite: 39, 40, 41, 42]
FEATURE_COLS = [
    'pred_x_km', 'pred_y_km', 'pred_z_km', 'pred_vx_km_s', 'pred_vy_km_s', 
    'pred_vz_km_s', 'avg_F10.7_ADJ', 'avg_kP_SUM', 'avg_AP_AVG', 'avg_ISN_AVG', 
    'max_KP_SUM', 'F10.7_ADJ_LAST81_at_pred', 'F10.7_ADJ_CENTER81_at_pred', 
    'gravity_potential_km2s2', 'gravity_ax_km', 'gravity_ay_km', 
    'gravity_az_km', 'time_since_epoch_days'
]

# [cite_start]The target error variables that the model predicts [cite: 48]
TARGETS = ['dx_km', 'dy_km', 'dz_km', 'dvx_km_s', 'dvy_km_s', 'dvz_km_s']

# --- Flask Routes ---
@app.route("/predict", methods=["POST"])
def predict():
    if not model or not scaler:
        return jsonify({"error": "Model or scaler not loaded. Check server logs."}), 500

    try:
        data = request.get_json()
        
        # [cite_start]1. Assemble into a DataFrame with columns in the correct order [cite: 37, 38]
        input_df = pd.DataFrame(data, index=[0])
        
        # Ensure all required features are present
        missing_cols = [col for col in FEATURE_COLS if col not in input_df.columns]
        if missing_cols:
            return jsonify({"error": f"Missing required features: {missing_cols}"}), 400
            
        X = input_df[FEATURE_COLS]

        # 2. Preprocessing
        # [cite_start]Note: The PDF mentions clipping 'max_KP_SUM' to its 0.5th and 99.5th percentiles. [cite: 43]
        # This step should ideally use the exact percentile values from the training data.
        # If the loaded 'feature_scaler.pkl' does not handle this, it should be done here.
        # Example: X['max_KP_SUM'] = X['max_KP_SUM'].clip(lower=LOWER_BOUND, upper=UPPER_BOUND)
        
        # [cite_start]Apply scaling using the loaded scaler [cite: 43]
        X_scaled = scaler.transform(X)

        # 3. Prediction
        # [cite_start]The MultiOutputRegressor predicts all six error components at once [cite: 46, 47]
        predicted_error = model.predict(X_scaled)[0] # Get the first (and only) prediction

        # 4. Calculate Corrected State
        # [cite_start]Add the predicted error to the baseline SGP4 prediction [cite: 8, 9, 51]
        baseline_prediction = X[['pred_x_km', 'pred_y_km', 'pred_z_km', 'pred_vx_km_s', 'pred_vy_km_s', 'pred_vz_km_s']].values[0]
        corrected_state = baseline_prediction + predicted_error
        
        # Format the response
        response = {
            "corrected_x_km": float(corrected_state[0]),
            "corrected_y_km": float(corrected_state[1]),
            "corrected_z_km": float(corrected_state[2]),
            "corrected_vx_km_s": float(corrected_state[3]),
            "corrected_vy_km_s": float(corrected_state[4]),
            "corrected_vz_km_s": float(corrected_state[5])
        }
        
        return jsonify(response)

    except Exception as e:
        return jsonify({"error": f"An error occurred during prediction: {str(e)}"}), 500

@app.route("/", methods=["GET"])
def home():
    return "SGP4 Accuracy Enhancement Model API is running!"

if __name__ == "__main__":
    # Running on port 5003 to avoid conflict with the other example app
    app.run(host='0.0.0.0', port=5003, debug=True)