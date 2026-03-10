# Sales Forecasting using Time Series Analysis

This project builds a **time series forecasting model** to predict future sales using historical sales data. The project uses the **Holt-Winters Exponential Smoothing** technique to analyze trends and seasonality in monthly sales.

---

## Project Overview

Sales forecasting is important for businesses to plan inventory, staffing, and marketing strategies.

This project processes historical sales data, converts it into a **monthly time series**, and applies a forecasting model to predict future sales values.

The model learns patterns such as **trend and seasonal behavior** from past sales data.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Statsmodels
* Scikit-learn

---

## Data Preprocessing Steps

The following preprocessing steps were performed:

1. Loading dataset using Pandas
2. Checking dataset information and missing values
3. Converting **Order Date** column to datetime format
4. Sorting the dataset based on date
5. Aggregating daily sales into **monthly total sales**

---

## Time Series Analysis

The sales data was analyzed using:

* Monthly sales trend visualization
* Rolling mean (3-month moving average)

Rolling averages help smooth fluctuations and reveal the overall sales trend.

---

## Model Used

The forecasting model used is:

**Holt-Winters Exponential Smoothing**

This model is suitable for time-series data that contains:

* Trend patterns
* Seasonal variations

The model was trained using historical monthly sales data.

---

## Train-Test Split

The dataset was divided into:

* **Training Data** – used to train the forecasting model
* **Testing Data** – used to evaluate model performance

The last **12 months of sales data** were reserved for testing.

---

## Model Evaluation

The forecasting performance was evaluated using:

* **Root Mean Squared Error (RMSE)**
* **Mean Absolute Error (MAE)**
* **Mean Absolute Percentage Error (MAPE)**

Example output:

RMSE: **12742**
MAE: **11332**
MAPE: **22.46%**

The model achieved approximately **77.5% forecasting accuracy**.

---

## Visualization

The project generates several visualizations including:

* Monthly Sales Trend
* Rolling Mean Trend
* Actual vs Forecast Comparison
* Future Sales Prediction Graph

These visualizations help interpret historical patterns and predicted future sales.

---

## Project Structure

sales-forecasting-time-series
│
├── sales_forecasting.py
├── train.csv
├── README.md

---

## How to Run the Project

### 1. Install required libraries

pip install pandas numpy matplotlib scikit-learn statsmodels


### 2. Run the script

python sales_forecasting.py


## Results

* Successfully implemented **time series forecasting model**
* Converted raw sales data into **monthly sales trends**
* Predicted future sales for **12 months**
* Achieved approximately **77.5% prediction accuracy**

---

Created by: Joekim Maria Kishore J
