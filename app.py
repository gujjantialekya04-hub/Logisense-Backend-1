from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib

app = Flask(__name__)
CORS(app)

# Load Models
delay_model = joblib.load("late_delivery_model.pkl")
ship_model = joblib.load("shipping_days_model.pkl")
profit_model = joblib.load("profit_model.pkl")


@app.route("/")
def home():
    return "LogiSense Prediction API Running"


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    try:

        # ==================================================
        # MODEL 1 : LATE DELIVERY RISK
        # ==================================================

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

        # ==================================================
        # CREATE ROUTE
        # ==================================================

        route = (
            str(data["Customer City"])
            + "_"
            + str(data["Order City"])
        )

        # ==================================================
        # MODEL 2 : PROFITABILITY
        # ==================================================

        profit_df = pd.DataFrame([{
            "Type": data["Type"],
            "Days for shipment (scheduled)": data["Days for shipment (scheduled)"],
            "Benefit per order": data["Benefit per order"],
            "Category Name": data["Category Name"],
            "Customer City": data["Customer City"],
            "Customer Country": data["Customer Country"],
            "Customer Segment": data["Customer Segment"],
            "Customer State": data["Customer State"],
            "Department Name": data["Department Name"],
            "Order City": data["Order City"],
            "Order Country": data["Order Country"],
            "Order Item Discount": data["Order Item Discount"],
            "Order Item Quantity": data["Order Item Quantity"],
            "Product Name": data["Product Name"],
            "Shipping Mode": data["Shipping Mode"],
            "Route": route,
            "Predicted_Delay_Prob": delay_prob
        }])

        profitable = int(
            profit_model.predict(profit_df)[0]
        )

        profitability = (
            "Profitable"
            if profitable == 1
            else "Not Profitable"
        )

        # ==================================================
        # MODEL 3 : SHIPPING DAYS
        # ==================================================

        ship_df = pd.DataFrame([{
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
            "Predicted_Delivery_Days": 0
        }])

        predicted_days = float(
            ship_model.predict(ship_df)[0]
        )
        print("Profitability:", profitability)
        print("Shipping Days:", predicted_days)

        return jsonify({
            "lateRisk": round(delay_prob * 100, 2),
            "shippingDays": round(predicted_days, 2),
            "profitability": profitability
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })


if __name__ == "__main__":
    app.run(debug=True)