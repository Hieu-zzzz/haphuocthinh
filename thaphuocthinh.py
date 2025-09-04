import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# Using a reliable direct link for the bodyfat dataset
url = "https://raw.githubusercontent.com/vittorioaddona/data/main/BodyFat.csv"
df = pd.read_csv(url)

print("Các cột trong DataFrame:")
print(df.columns)
X = df.drop("BF", axis=1)
y = df["BF"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Dữ liệu đã được tải và xử lý thành công.")
print(f"Kích thước tập huấn luyện: {X_train_scaled.shape}")
print(f"Kích thước tập kiểm tra: {X_test_scaled.shape}")

# Build the ANN model
model = Sequential([
    Dense(64, activation="relu", input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(1)  # Output layer for regression
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])
history = model.fit(X_train_scaled, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=0)
loss, mae = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Đánh giá mô hình trên tập kiểm tra: Loss = {loss:.4f}, MAE = {mae:.4f}")
model.save("body_fat_model.h5")
print("Mô hình đã được huấn luyện và lưu thành công.")
