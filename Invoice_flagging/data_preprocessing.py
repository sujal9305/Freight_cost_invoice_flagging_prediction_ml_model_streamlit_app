import pandas as pd
import  sqlite3
import seaborn as sns
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os
from pathlib import Path
print(Path(r"C:\DATA analyst\mydatabase\data\inventory.db").exists())

def load_invoice_data():
    conn=sqlite3.connect(r"C:\DATA analyst\mydatabase\data\inventory.db")
    query="""
            WITH purchase_agg AS (
                SELECT
                    p.PONumber,
                    COUNT(DISTINCT p.Brand) AS total_brands,
                    SUM(p.Quantity) AS total_item_quantity,
                    SUM(p.Dollars) AS total_item_dollars,
                    AVG(julianday(p.ReceivingDate) - julianday(p.PODate)) AS avg_receiving_delay
                FROM purchases p
                GROUP BY p.PONumber
            )

            SELECT
                vi.PONumber,
                vi.Quantity AS invoice_quantity,
                vi.Dollars AS invoice_dollars,
                vi.Freight,
                (julianday(vi.InvoiceDate) - julianday(vi.PODate)) AS day_PO_to_invoice,
                (julianday(vi.PayDate) - julianday(vi.InvoiceDate)) AS days_to_pay,
                pa.total_brands,
                pa.total_item_quantity,
                pa.total_item_dollars,
                pa.avg_receiving_delay
            FROM vendor_invoice vi
            LEFT JOIN purchase_agg pa
                ON vi.PONumber = pa.PONumber
            """
    df=pd.read_sql_query(query,conn)
    conn.close()
    return df

# def load_vendor_invoice_data():
#     conn=sqlite3.connect(r"C:\DATA analyst\mydatabase\data\inventory.db")
def create_invoice_risk_table(row):
    if abs(row["invoice_dollars"] - row["total_item_dollars"]) / row["total_item_dollars"] > 0.2:
        return 1
    if row["avg_receiving_delay"] > 7:
        return 1
    if row["days_to_pay"] > 30:
        return 1
    return 0

def apply_labels(df):
    df["flagged_invoice"]=df.apply(create_invoice_risk_table,axis=1)
    return df

def split_data(df,features,target):
    X=df[features]
    Y=df[target]           
    return train_test_split(X, Y, test_size=0.2, random_state=42)

def scale_features(X_train, X_test, scaler_path="models/scaler.pkl"):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)

    return X_train_scaled, X_test_scaled

