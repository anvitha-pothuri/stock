import yfinance as yf
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Download stock data (Apple)
data = yf.download("AAPL", start="2023-01-01", end="2024-01-01")

# Keep only closing price
data = data[['Close']]

# Create Day column
data['Day'] = range(len(data))

# Features and Target
X = data[['Day']]
y = data['Close']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict next day's price
next_day = [[len(data)]]
prediction = model.predict(next_day)

print("Predicted Next Day Closing Price: $", prediction[0])

# Plot actual prices
plt.figure(figsize=(10,5))
plt.plot(data['Day'], y, label="Actual Price")

# Plot regression line
plt.plot(data['Day'], model.predict(X), color='red', label="Regression Line")

plt.xlabel("Day")
plt.ylabel("Closing Price")
plt.title("Stock Price Prediction")
plt.legend()
plt.show()