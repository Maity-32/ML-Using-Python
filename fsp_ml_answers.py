import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

# 1. Missing Values Handling
data = {'Marks': [80, 90, np.nan, 70, np.nan]}
df = pd.DataFrame(data)

print("Original DataFrame:")
print(df)

print("\nMissing Values:")
print(df.isnull())

df_mean = df.fillna(df['Marks'].mean())
print("\nAfter Replacing with Mean:")
print(df_mean)

df_median = df.fillna(df['Marks'].median())
print("\nAfter Replacing with Median:")
print(df_median)

df_drop = df.dropna()
print("\nAfter Dropping Missing Rows:")
print(df_drop)


# 2. Duplicate Rows Handling
data = {
    'Name': ['A', 'B', 'B', 'C', 'A'],
    'Age': [20, 21, 21, 22, 20]
}

df = pd.DataFrame(data)

print("\nOriginal Dataset:")
print(df)

print("\nDuplicate Rows:")
print(df.duplicated())

df_no_duplicates = df.drop_duplicates()

print("\nDataset After Removing Duplicates:")
print(df_no_duplicates)


# 3. Min-Max Normalization
values = [12, 25, 40, 55, 70]

xmin = min(values)
xmax = max(values)

normalized = []

for x in values:
    x_new = (x - xmin) / (xmax - xmin)
    normalized.append(x_new)

print("\nNormalized Values:")
print(normalized)


# 4. Z-Score Standardization
data = [10, 20, 30, 40, 50]

mean = np.mean(data)
std = np.std(data)

print("\nMean =", mean)
print("Standard Deviation =", std)

z_scores = []

for x in data:
    z = (x - mean) / std
    z_scores.append(z)

print("Z-Score Normalized Data:")
print(z_scores)


# 5. Outlier Detection Using Z-Score
data = [10, 12, 14, 15, 18, 100]

mean = np.mean(data)
std = np.std(data)

print("\nMean =", mean)
print("Standard Deviation =", std)

print("\nOutliers:")

for x in data:
    z = (x - mean) / std

    if abs(z) > 2:
        print(x, "is an Outlier")


# 6. Label Encoding
colors = ["Red", "Blue", "Green", "Blue"]

encoder = LabelEncoder()

encoded = encoder.fit_transform(colors)

print("\nOriginal Data:")
print(colors)

print("\nEncoded Labels:")
print(encoded)


# 7. One-Hot Encoding
df = pd.DataFrame({
    'City': ['Kolkata', 'Delhi', 'Mumbai', 'Chennai']
})

one_hot = pd.get_dummies(df['City'])

print("\nOne-Hot Encoded Data:")
print(one_hot)


# 8. StandardScaler Using Scikit-learn
data = {
    'Height': [150, 160, 170, 180, 190],
    'Weight': [50, 60, 70, 80, 90]
}

df = pd.DataFrame(data)

scaler = StandardScaler()

scaled_data = scaler.fit_transform(df)

print("\nScaled Data:")
print(scaled_data)


# 9. Compare Min-Max Scaling and Standardization
data = {
    'Values': [10, 20, 30, 40, 50]
}

df = pd.DataFrame(data)

minmax = MinMaxScaler()
minmax_scaled = minmax.fit_transform(df)

standard = StandardScaler()
standard_scaled = standard.fit_transform(df)

print("\nOriginal Data:")
print(df)

print("\nMin-Max Scaled Data:")
print(minmax_scaled)

print("\nStandardized Data:")
print(standard_scaled)


# 10. Convert Numeric Strings into Integer Type
df = pd.DataFrame({
    'Numbers': ['10', '20', '30', '40']
})

print("\nBefore Conversion:")
print(df.dtypes)

df['Numbers'] = df['Numbers'].astype(int)

print("\nAfter Conversion:")
print(df.dtypes)

print("\nConverted Data:")
print(df)