import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("churn.csv")

print("\n===== BASIC INFO =====")
print(df.head())
print(df.shape)
print(df.info())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Fix TotalCharges for EDA too
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Target distribution
print("\n===== CHURN DISTRIBUTION =====")
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True))

sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.show()

# Numeric summary
print("\n===== NUMERIC SUMMARY =====")
print(df.describe())

# Monthly charges vs churn
sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.title("Monthly Charges vs Churn")
plt.show()

# Tenure vs churn
sns.boxplot(x="Churn", y="tenure", data=df)
plt.title("Tenure vs Churn")
plt.show()

# Contract type vs churn
sns.countplot(x="Contract", hue="Churn", data=df)
plt.title("Contract Type vs Churn")
plt.xticks(rotation=20)
plt.show()

# Internet service vs churn
sns.countplot(x="InternetService", hue="Churn", data=df)
plt.title("Internet Service vs Churn")
plt.show()

# Correlation heatmap (numeric only)
df_num = df.copy()
df_num["Churn"] = df_num["Churn"].map({"Yes":1, "No":0})

corr = df_num.corr(numeric_only=True)

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

print("\nEDA DONE ✅")
