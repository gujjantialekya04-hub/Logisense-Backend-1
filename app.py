from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib

app = Flask(__name__)
CORS(app)

# Load Models
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

delay_model = joblib.load(
    os.path.join(BASE_DIR, "late_delivery_model.pkl")
)

profit_model = joblib.load(
    os.path.join(BASE_DIR, "shipping_days_model.pkl")
)

ship_model = joblib.load(
    os.path.join(BASE_DIR, "profit_model.pkl")
)

print("PROFIT MODEL FEATURES:")
print(profit_model.feature_names_)

print("SHIP MODEL FEATURES:")
print(ship_model.feature_names_)

@app.route("/")
def home():
    return "LogiSense Prediction API Running"


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json
    if not data:
      return jsonify({
        "error": "No JSON data received"
      }), 400

    try:

        # ==============================
        # MODEL 1 : DELAY RISK
        # ==============================

        delay_df = pd.DataFrame([{
            "Type": data["Type"],
            "Days for shipment (scheduled)": data["Days for shipment (scheduled)"],
            "Sales per customer": data["Sales per customer"],
            "Customer City": data["Customer City"],
            "Customer Segment": data["Customer Segment"],
            "Order City": data["Order City"],
            "Order Item Quantity": data["Order Item Quantity"],
            "Shipping Mode": data["Shipping Mode"]
        }])

        delay_prob = float(
            delay_model.predict_proba(delay_df)[0][1]
        )

        # ==============================
        # CREATE ROUTE
        # ==============================

        route = (
            str(data["Customer City"])
            + "_"
            + str(data["Order City"])
        )

        # ==============================
        # MODEL 2 : SHIPPING DAYS
        # ==============================

        shipping_df = pd.DataFrame([{
            "Type": data["Type"],
            "Days for shipment (scheduled)": data["Days for shipment (scheduled)"],
            "Category Name": data["Category Name"],
            "Customer City": data["Customer City"],
            "Customer Segment": data["Customer Segment"],
            "Department Name": data["Department Name"],
            "Order City": data["Order City"],
            "Order Item Discount": data["Order Item Discount"],
            "Order Item Quantity": data["Order Item Quantity"],
            "Product Name": data["Product Name"],
            "Shipping Mode": data["Shipping Mode"],
            "Route": route,
            "Predicted_Delay_Prob": delay_prob
        }])

        predicted_days = float(
            profit_model.predict(shipping_df)[0]
        )

        # ==============================
        # MODEL 3 : PROFITABILITY
        # ==============================

        profit_df = pd.DataFrame([{
            "Type": data["Type"],
            "Days for shipment (scheduled)": data["Days for shipment (scheduled)"],
            "Sales per customer": data["Sales per customer"],
            "Category Name": data["Category Name"],
            "Customer City": data["Customer City"],
            "Customer Segment": data["Customer Segment"],
            "Department Name": data["Department Name"],
            "Order City": data["Order City"],
            "Order Item Discount": data["Order Item Discount"],
            "Order Item Quantity": data["Order Item Quantity"],
            "Product Name": data["Product Name"],
            "Product Price": data["Product Price"],
            "Shipping Mode": data["Shipping Mode"],
            "Predicted_Delay_Prob": delay_prob,
            "Predicted_Delivery_Days": predicted_days
        }])

        profitable = int(
            ship_model.predict(profit_df)[0]
        )

        profitability = (
            "Profitable"
            if profitable == 1
            else "Not Profitable"
        )

        return jsonify({
            "lateRisk": round(delay_prob * 100, 2),
            "shippingDays": round(predicted_days, 2),
            "profitability": profitability
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({
            "error": str(e)
        }),500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)