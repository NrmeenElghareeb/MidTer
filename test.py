import requests
import json

# URL for the new Flask app
url = "http://127.0.0.1:5003/predict"

# [cite_start]Sample data containing all raw input features required by the model. [cite: 27, 28, 29, 30, 31, 32, 33, 34]
# These values are examples and should be replaced with actual data for a real prediction.
sample_data = {
    # Baseline SGP4 predictions
    "pred_x_km": 6878.14,
    "pred_y_km": 0.0,
    "pred_z_km": 0.0,
    "pred_vx_km_s": 0.0,
    "pred_vy_km_s": 7.61,
    "pred_vz_km_s": 0.0,
    
    # Space weather parameters+
    "avg_F10.7_ADJ": 145.5,#
    "avg_kP_SUM": 25.0,#
    "avg_AP_AVG": 12.0,#
    "avg_ISN_AVG": 75.0,#
    "max_KP_SUM": 30.0,
    "F10.7_ADJ_LAST81_at_pred": 148.2,#
    "F10.7_ADJ_CENTER81_at_pred": 146.0,

    # Gravitational parameters
    "gravity_potential_km2s2": -42.5,
    "gravity_ax_km": -0.009,
    "gravity_ay_km": 0.0,
    "gravity_az_km": 0.0,

    # Time parameter
    "time_since_epoch_days": 150.5
}

try:
    print("Sending request to the model API...")
    response = requests.post(url, json=sample_data)
    
    # This will raise an exception for HTTP error codes (4xx or 5xx)
    response.raise_for_status()

    print("Request successful!")
    print("Response from server (Corrected State):")
    # Pretty-print the JSON response
    print(json.dumps(response.json(), indent=2))

except requests.exceptions.HTTPError as e:
    print(f"HTTP Error: {e}")
    print("Response content:", e.response.text)
except requests.exceptions.ConnectionError as e:
    print(f"Connection Error: {e}")
    print("Please ensure the Flask application ('pdf_model_app.py') is running and accessible.")
except requests.exceptions.RequestException as e:
    print(f"An unexpected request error occurred: {e}")