import pandas as pd
import matplotlib.pyplot as plt
dataset= pd.read_csv("D:/Ascentia/Datasets/train.csv")

#Viewing Dataset
print(dataset)
print(dataset.info())
print(dataset.columns)
print(dataset.isnull().sum())

#Fixing datatype(DATE AND TIME) and sorting by date
dataset['Order Date'] = pd.to_datetime(dataset['Order Date'],dayfirst=True)
dataset = dataset.sort_values('Order Date')
print("\n SORTED BY DATE\n",dataset['Order Date'].head(10))

#Converting into monthly sales
monthly_sales = dataset.groupby(pd.Grouper(key='Order Date', freq='ME'))['Sales'].sum()
monthly_sales = monthly_sales.reset_index()
monthly_sales.columns = ['Date','Total Sales']
print("\nMONTHLY SALES\n", monthly_sales)

#Plotting Daily Sales
plt.figure(figsize=(14,6))
plt.plot(monthly_sales['Date'],monthly_sales['Total Sales'])
plt.title('Monthly Sales')
plt.xlabel('Date')
plt.ylabel('Total Sales')
plt.xticks(monthly_sales['Date'],rotation=45, ha='right')
plt.tight_layout()
plt.show()

#Setting Date as Index
monthly_sales = monthly_sales.set_index('Date')
print(monthly_sales.head())

#Rolling average 
monthly_sales['Rolling Mean'] = monthly_sales['Total Sales'].rolling(window = 3).mean()
plt.figure(figsize=(14,6))
plt.plot(monthly_sales['Total Sales'], label="Monthly Sales")
plt.plot(monthly_sales['Rolling Mean'], label='3 Month Rolling Mean', linestyle= '--', marker='.', ms=10)
plt.title('Monthly Sales with Trend')
plt.xlabel('Date')
plt.ylabel('Total Sales')
plt.tight_layout()
plt.legend()
plt.show()

#Train Test
print(len(monthly_sales.index))
train= monthly_sales.iloc[:-12]
test= monthly_sales.iloc[-12:]
print("Train Shape: ", train.shape)
print("Test Shape: ", test.shape)

#Holt-Winters Model
from statsmodels.tsa.holtwinters import ExponentialSmoothing
model = ExponentialSmoothing(train['Total Sales'], 
                             trend='add', 
                             seasonal='add', 
                             seasonal_periods=12).fit()
print("Model Fitted")

#Forecasting
model_forecast= model.forecast(steps=len(test))
model_forecast= model_forecast.clip(lower= 0)

#Comparing Actual and Forecasting
forecast_vs_actual= test.copy()
forecast_vs_actual['Forecast']= model_forecast.values

print("\n Forecast vs Actual: ")
print(forecast_vs_actual)

#RSME MAE
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
rmse= np.sqrt(mean_squared_error(test['Total Sales'], model_forecast))
mae= mean_absolute_error(test['Total Sales'], model_forecast)
mape = np.mean(np.abs((test['Total Sales'] - model_forecast) / test['Total Sales'])) * 100
print(f"\nRMSE: {rmse:.2f}, MAE: {mae:.2f}, MAPE: {mape:.2f}%")

#Visualization
plt.figure(figsize=(14,6))
plt.plot(forecast_vs_actual.index, forecast_vs_actual['Total Sales'], label='Actual', marker='o')
plt.plot(forecast_vs_actual.index, forecast_vs_actual['Forecast'], label='Forecast', linestyle='--', marker='s')
plt.title("Actual vs Forecast Comparison")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.tight_layout()
plt.show()

#Future Prediction
future_forecast = model.forecast(steps=12)
print("\nFuture 12 Months Forecast:")
print(future_forecast)

plt.figure(figsize=(14,6))
plt.plot(monthly_sales['Total Sales'], label='Historical Sales')
plt.plot(future_forecast, label='Future Forecast', linestyle='--', marker='o')
plt.title("Future Sales Prediction")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.tight_layout()
plt.show()















