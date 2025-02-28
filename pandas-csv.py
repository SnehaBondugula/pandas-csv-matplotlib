import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('data.csv')
print("Dataset Overview:")
print(df.info())
print("\nFirst 5 rows:")
print(df.head())

# Basic statistics and missing values
print("\nSummary Statistics:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())

# Averages of numerical columns
for col in df.select_dtypes(include=['number']).columns:
    print(f"\nAverage {col}: {df[col].mean():.2f}")

# Unique categories
if 'Category' in df.columns:
    print("\nUnique Categories:")
    print(df['Category'].value_counts())

# Bar Chart: Sales by Category
if {'Category', 'Sales'}.issubset(df.columns):
    plt.figure(figsize=(10, 5))
    df.groupby('Category')['Sales'].sum().plot(kind='bar', color='skyblue')
    plt.title('Total Sales by Category')
    plt.xlabel('Category')
    plt.ylabel('Total Sales')
    plt.xticks(rotation=45)
    plt.show()

# Scatter Plot: Sales vs. Profit
if {'Sales', 'Profit'}.issubset(df.columns):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=df['Sales'], y=df['Profit'], alpha=0.7)
    plt.title('Sales vs. Profit')
    plt.xlabel('Sales')
    plt.ylabel('Profit')
    plt.show()

# Heatmap: Feature Correlations
num_df = df.select_dtypes(include=['number'])
if not num_df.empty:
    plt.figure(figsize=(10, 6))
    sns.heatmap(num_df.corr(), annot=True, cmap='coolwarm', linewidths=0.5)
    plt.title('Feature Correlation Heatmap')
    plt.show()
else:
    print("No numeric columns available for correlation heatmap.")

# Histogram: Sales Distribution
if 'Sales' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Sales'], bins=20, kde=True, color='blue')
    plt.title('Distribution of Sales')
    plt.xlabel('Sales')
    plt.ylabel('Frequency')
    plt.show()

# Boxplot: Sales by Category
if {'Category', 'Sales'}.issubset(df.columns):
    plt.figure(figsize=(10, 5))
    sns.boxplot(x=df['Category'], y=df['Sales'], palette='coolwarm')
    plt.title('Sales Distribution by Category')
    plt.xlabel('Category')
    plt.ylabel('Sales')
    plt.xticks(rotation=45)
    plt.show()

print("Analysis completed.")