!pip install pandas numpy tensorflow scikit-learn matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Conv1D, MaxPooling1D, Flatten, Dropout
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
from time import time

# Step 1: Load & Preprocess Data
files = [
    pd.read_csv('/content/daily_42602_2024.csv'),
    pd.read_csv('/content/daily_42401_2024.csv'),
    pd.read_csv('/content/daily_42101_2024.csv'),
    pd.read_csv('/content/daily_44201_2024.csv')
]
pollutants = ['PM2.5', 'Ozone']

def filter_data(file):
    return file[file['Parameter Name'].isin(pollutants)][['Date Local', 'Parameter Name', 'Arithmetic Mean', 'AQI']]

data = pd.concat([filter_data(f) for f in files])
data['Date Local'] = pd.to_datetime(data['Date Local'])
data = pd.get_dummies(data, columns=['Parameter Name'])

columns = ['Arithmetic Mean', 'AQI']
if 'Parameter Name_Ozone' in data.columns:
    columns.append('Parameter Name_Ozone')
if 'Parameter Name_PM2.5' in data.columns:
    columns.append('Parameter Name_PM2.5')

X = data[columns]
y = (data['AQI'] > 100).astype(int)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
X_train_r = np.expand_dims(X_train, axis=2)
X_test_r = np.expand_dims(X_test, axis=2)

# Step 2: Model Definitions
def create_lstm_model(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        LSTM(32),
        Dense(16, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def create_cnn_model(input_shape):
    model = Sequential([
        Conv1D(64, kernel_size=2, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Step 3: Evaluation & Visualization
def evaluate_dl_model(model, X_test, y_test, name):
    y_proba = model.predict(X_test).flatten()
    y_pred = (y_proba >= 0.5).astype(int)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"Model: {name}")
    print(f"Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f} | AUC: {roc_auc:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues')
    plt.title(f"{name} - Confusion Matrix")
    plt.grid(False)
    plt.tight_layout()
    plt.show()

    return fpr, tpr, roc_auc, name

# Step 4: Train Models
print("Training LSTM...")
lstm = create_lstm_model((X_train_r.shape[1], 1))
lstm.fit(X_train_r, y_train, epochs=10, batch_size=64, validation_data=(X_test_r, y_test), verbose=1)
lstm_fpr, lstm_tpr, lstm_auc, lstm_name = evaluate_dl_model(lstm, X_test_r, y_test, "LSTM")

print("Training CNN...")
cnn = create_cnn_model((X_train_r.shape[1], 1))
cnn.fit(X_train_r, y_train, epochs=10, batch_size=64, validation_data=(X_test_r, y_test), verbose=1)
cnn_fpr, cnn_tpr, cnn_auc, cnn_name = evaluate_dl_model(cnn, X_test_r, y_test, "CNN")

# Step 5: ROC Comparison
plt.figure(figsize=(10, 7))
plt.plot(lstm_fpr, lstm_tpr, label=f"{lstm_name} AUC = {lstm_auc:.2f}")
plt.plot(cnn_fpr, cnn_tpr, label=f"{cnn_name} AUC = {cnn_auc:.2f}")
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show()

