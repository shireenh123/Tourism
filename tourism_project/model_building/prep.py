import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism.csv")
df.drop(columns=["CustomerID"], inplace=True)

#Check missing values
print(df.isnull().sum())

#checking duplicate
print("Duplicate records:", df.duplicated().sum())

#checking gender values fe male to female
df['Gender'] = df['Gender'].replace({
    'Fe Male': 'Female'
})


df['MaritalStatus'] = df['MaritalStatus'].replace({
    'Unmarried': 'Single'
})


X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the (imbalanced) failure ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
