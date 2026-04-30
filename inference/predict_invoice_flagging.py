import joblib
import pandas as pd

model_path = r"C:\DATA analyst\mydatabase\invoice_flagging\models\invoice_flagging_model.pkl"
scaler_path = r"C:\DATA analyst\mydatabase\invoice_flagging\models\scaler.pkl"

FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars"
]

def load_model(model_path: str = model_path):
    return joblib.load(model_path)

def load_scaler(scaler_path: str = scaler_path):
    return joblib.load(scaler_path)


def predict_invoice_flag(input_data):
    model = load_model()
    scaler = load_scaler()

    input_df = pd.DataFrame(input_data)

    # ✅ Ensure correct column order
    input_df = input_df[FEATURES]

    # ✅ Apply scaling
    input_scaled = scaler.transform(input_df)

    # Predict
    predictions = model.predict(input_scaled)

    input_df["Predicted_Flag"] = predictions

    return input_df


if __name__ == "__main__":
    sample_rows = [
    {
        "invoice_dollars": 10000,
        "total_item_dollars": 9800,   # small difference (2%)
        "avg_receiving_delay": 5,     # ≤ 7
        "days_to_pay": 20             # ≤ 30
    },
    {
        "invoice_dollars": 20000,
        "total_item_dollars": 19500,  # small difference (2.5%)
        "avg_receiving_delay": 3,
        "days_to_pay": 15
    },
    {
        "invoice_dollars": 8000,
        "total_item_dollars": 7900,   # small difference (~1.2%)
        "avg_receiving_delay": 6,
        "days_to_pay": 25
    }
    ]    
    prediction = predict_invoice_flag(sample_rows)
    print(prediction)