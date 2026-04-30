import os
import joblib
from model_evaluation import train_random_forest, evaluate_classifier    
from data_preprocessing import load_invoice_data, apply_labels, scale_features, split_data

FEATURES = [
    "invoice_quantity", 
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars",
]

TARGET = "flagged_invoice"

def main():
    
    os.makedirs("models", exist_ok=True)

    df = load_invoice_data()
    df = apply_labels(df)
    
    # prepare data
    X_train, X_test, Y_train, Y_test = split_data(df, FEATURES, TARGET)

    X_train_scaled, X_test_scaled = scale_features(
        X_train, X_test
    )

    grid_search = train_random_forest(X_train_scaled, Y_train)

    evaluate_classifier(grid_search, X_test_scaled, Y_test, "Random Forest Classifier")

    joblib.dump(grid_search, "models/invoice_flagging_model.pkl")
    print("\nModel saved: invoice_flagging_model.pkl")

if __name__ == "__main__":
    main()