# my-1st-github
"""
Project: Blockchain-Enabled Federated Intrusion Detection System
Author: Sawera Kanwal
Dataset: CICIoT2023
Module: Data Preprocessing Pipeline

Description:
This script performs data cleaning, feature encoding,
and normalization for IoT intrusion detection.
"""

# ===============================
# Import Libraries
# ===============================
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


# ===============================
# 1. Load Dataset
# ===============================
def load_dataset(file_path):
    data = pd.read_csv(file_path)
    print("Dataset Loaded Successfully")
    return data


# ===============================
# 2. Data Cleaning
# ===============================
def clean_data(data):
    # Remove duplicate records
    data = data.drop_duplicates()

    # Remove missing values
    data = data.dropna()

    print("Data Cleaning Completed")
    return data


# ===============================
# 3. Feature Encoding
# ===============================
def encode_features(data):
    encoder = LabelEncoder()

    for column in data.columns:
        if data[column].dtype == 'object':
            data[column] = encoder.fit_transform(data[column])

    print("Feature Encoding Completed")
    return data


# ===============================
# 4. Normalization (Min-Max)
# ===============================
def normalize_features(data):
    scaler = MinMaxScaler()

    numerical_columns = data.select_dtypes(
        include=['int64', 'float64']
    ).columns

    data[numerical_columns] = scaler.fit_transform(
        data[numerical_columns]
    )

    print("Normalization Completed")
    return data


# ===============================
# 5. Save Processed Dataset
# ===============================
def save_data(data, output_path):
    data.to_csv(output_path, index=False)
    print("Processed Dataset Saved")


# ===============================
# Main Execution Pipeline
# ===============================
if __name__ == "__main__":

    input_file = "CICIoT2023.csv"
    output_file = "processed_CICIoT2023.csv"

    dataset = load_dataset(input_file)
    dataset = clean_data(dataset)
    dataset = encode_features(dataset)
    dataset = normalize_features(dataset)

    save_data(dataset, output_file)

    print("Preprocessing Pipeline Completed Successfully")
