# import lib
import pandas as pd
import matplotlib.pyplot as plt

# load dataset
df=pd.read_csv("Task-2/dataset/ds_salaries.csv")
print("first 5 row")
print(df.head())

print(df.info())    
print(df.describe())
print(df.isnull().sum())

# drop unncessary column
if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0",axis=1, inplace=True)

# handling missing value
print(df.isnull().sum())
df.dropna(inplace=True)

# encode categorical columns
from sklearn.preprocessing import LabelEncoder

le=LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col]=le.fit_transform(df[col])
print("\n Encoded data:")
print(df.head())

# save cleaned data
df.to_csv("Task-2/dataset/cleaned_ds_salaries.csv", index=False)
print("\nCleaned data saved.")

# split features and target
X=df.drop("salary_in_usd", axis=1)
Y=df["salary_in_usd"]

# Train-test split
from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X,Y, test_size=0.2,random_state=42
)

# Train Linear reg
from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train,Y_train)

lr_pred=lr.predict(X_test)

# Train Random forest classifier
from sklearn.ensemble import RandomForestClassifier

rfc = RandomForestClassifier()
rfc.fit(X_train,Y_train)

rfc_pred=rfc.predict(X_test)

# Train Random Forst regressor
from sklearn.ensemble import RandomForestRegressor

rfr= RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
rfr.fit(X_train,Y_train)
rfr_pred=rfr.predict(X_test)

# evalution metrics
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

print("\nLinear Regression:")
print("R2 Score:", r2_score(Y_test, lr_pred))
print("MAE:", mean_absolute_error(Y_test, lr_pred))
print("MAS:", mean_squared_error(Y_test, lr_pred))

print("\nRandom Forest Classifier:")
print("R2 Score:", r2_score(Y_test, rfc_pred))
print("MAE:", mean_absolute_error(Y_test, rfc_pred))
print("MAS:", mean_squared_error(Y_test, rfc_pred))

print("\nRandom forest regressor:")
print("R2 Score:", r2_score(Y_test, rfr_pred))
print("MAE:", mean_absolute_error(Y_test, rfr_pred))
print("MAS:", mean_squared_error(Y_test, rfr_pred))


# plot actual vs predicted
plt.figure(figsize=(8,6))
plt.scatter(Y_test,rfr_pred)

plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual vs predicted salary")

plt.savefig("Task-2/output/prediction_plot.png")
plt.show()

print("\n Plot saved in output folder.")



