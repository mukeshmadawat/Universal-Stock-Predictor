from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

app = Flask(__name__, static_folder='../frontend', static_url_path='/')
CORS(app)

@app.route('/')
def index():
    return app.send_static_file('index.html')

# --- SMART COLUMN DETECTION ---
def find_target_column(df):
    """Auto-detects the closing price column regardless of naming."""
    keywords = ['close', 'closing', 'price', 'last', 'value']
    for col in df.columns:
        if any(key in col.lower() for key in keywords):
            return col
    return None

def find_date_column(df):
    """Auto-detects the date column regardless of naming."""
    keywords = ['date', 'time', 'timestamp', 'year']
    for col in df.columns:
        if any(key in col.lower() for key in keywords):
            return col
    return None

# --- ML / DL TRAINING ---
def process_and_predict(df):
    # 1. Smart column detection
    price_col = find_target_column(df)
    date_col  = find_date_column(df)

    if not price_col:
        return None, "Could not auto-detect a price column. Ensure your file has a column like 'Close', 'Close Price', or 'Last Price'."

    # 2. Data cleaning — strip commas (e.g. international "1,200.50" format)
    df[price_col] = pd.to_numeric(
        df[price_col].astype(str).str.replace(',', ''), errors='coerce'
    )
    df = df.dropna(subset=[price_col])

    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.dropna(subset=[date_col])
        df = df.sort_values(date_col)

    # 3. Scale
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(df[[price_col]])

    # 4. Prepare 60-day lookback sequences
    window_size = 60
    if len(data_scaled) < window_size + 20:
        return None, f"Dataset too small ({len(df)} rows after cleaning). Need at least 80 rows."

    X, y = [], []
    for i in range(window_size, len(data_scaled)):
        X.append(data_scaled[i-window_size:i, 0])
        y.append(data_scaled[i, 0])

    X, y   = np.array(X), np.array(y)
    split  = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # 5. Train Linear Regression
    ml_model = LinearRegression()
    ml_model.fit(X_train, y_train)
    ml_preds = ml_model.predict(X_test)
    ml_r2    = ml_model.score(X_test, y_test)

    # 6. Train LSTM (2-layer improved architecture)
    X_train_lstm = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test_lstm  = X_test.reshape(X_test.shape[0],  X_test.shape[1],  1)

    dl_model = Sequential([
        LSTM(units=64, return_sequences=True, input_shape=(window_size, 1)),
        Dropout(0.2),
        LSTM(units=64, return_sequences=False),
        Dropout(0.2),
        Dense(units=32, activation='relu'),
        Dense(units=1)
    ])
    dl_model.compile(optimizer='adam', loss='mse')
    dl_model.fit(
        X_train_lstm, y_train,
        epochs=15,
        batch_size=32,
        validation_split=0.1,
        verbose=0
    )

    dl_preds = dl_model.predict(X_test_lstm).flatten()

    # R² for LSTM
    ss_res = np.sum((y_test - dl_preds) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    dl_r2  = float(1 - ss_res / ss_tot)

    # Inverse transform to real prices
    actual   = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    ml_final = scaler.inverse_transform(ml_preds.reshape(-1, 1)).flatten()
    dl_final = scaler.inverse_transform(dl_preds.reshape(-1, 1)).flatten()

    # Build date labels
    if date_col:
        dates = df[date_col].dt.strftime('%Y-%m-%d').tolist()[-len(actual):]
    else:
        dates = [str(i) for i in range(len(actual))]

    return {
        "price_col": price_col,          # Detected column name → frontend uses this for labels
        "dates":     dates,
        "actual":    actual.tolist(),
        "ml_preds":  ml_final.tolist(),
        "dl_preds":  dl_final.tolist(),
        "metrics": {
            "ml_rmse":     float(np.sqrt(np.mean((actual - ml_final) ** 2))),
            "dl_rmse":     float(np.sqrt(np.mean((actual - dl_final) ** 2))),
            "ml_accuracy": round(float(ml_r2) * 100, 2),
            "dl_accuracy": round(float(dl_r2) * 100, 2)
        }
    }, None

# --- API ENDPOINTS ---
@app.route('/api/upload-and-predict', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file detected. Please upload a CSV or Excel file."}), 400

    file     = request.files['file']
    filename = file.filename.lower()

    try:
        if filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif filename.endswith('.xlsx') or filename.endswith('.xls'):
            df = pd.read_excel(file, engine='openpyxl')
        else:
            return jsonify({"error": "Unsupported file type. Please upload a .csv or .xlsx file."}), 400
    except Exception as e:
        return jsonify({"error": f"Failed to read file: {str(e)}"}), 500

    results, error = process_and_predict(df)
    if error:
        return jsonify({"error": error}), 400

    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
