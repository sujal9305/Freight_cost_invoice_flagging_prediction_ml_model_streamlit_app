import joblib
import pandas as pd

model_path = r"C:\DATA analyst\mydatabase\ Freight_cost_prediction\models\predict_freight_model.pkl"

def load_model(model_path: str = model_path):
    """
    Load trained freight cost prediction model.
    """
    return joblib.load(model_path)


def predict_freight_cost(input_data):
    """
    Predict freight cost for new vendor invoices.

    Parameters:
    input_data : dict

    Returns:
    pd.DataFrame with predicted values
    """
    model = load_model()

    # Convert input to DataFrame
    input_df = pd.DataFrame(input_data)

    # Make prediction
    predictions = model.predict(input_df)

    # Add predictions to dataframe
    input_df["Predicted_Freight"] = predictions.round(2)

    return input_df


if __name__ == "__main__":
    # example
    sample_data = {
        "Dollars": [18500, 9000, 3000, 2000]   
    }

    prediction = predict_freight_cost(sample_data)
    print(prediction)