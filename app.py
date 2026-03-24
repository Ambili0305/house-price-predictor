import pandas as pd
from sklearn.linear_model import LinearRegression

# Create dataset
data = {
    "Size": [500, 800, 1000, 1200, 1500],
    "Price": [100000, 150000, 200000, 240000, 300000]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

# Feature and label
X = df[["Size"]]
y = df["Price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict with new input
new_size = [[1300]]
predicted_price = model.predict(new_size)

print("\nPredicted price for 1300 sqft house:")
print(f"${predicted_price[0]:,.2f}")