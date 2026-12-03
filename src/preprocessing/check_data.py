import pandas as pd

df = pd.read_csv("data/processed/linux_features.csv")

print("\nFirst 5 rows:")
print(df.head()) 

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset shape:")
print(df.shape)