import pandas as pd
import pickle

from sklearn.model_selection import(
train_test_split,
GridSearchCV
)

from sklearn.ensemble import(
RandomForestClassifier
)

# -------------------------
# Load Dataset
# -------------------------

df=pd.read_csv(
"heart.csv"
)

# -------------------------
# Features
# -------------------------

X=df.drop(
"target",
axis=1
)

y=df["target"]

# -------------------------
# Train Test Split
# -------------------------

X_train,X_test,y_train,y_test=(

train_test_split(

X,
y,

test_size=.2,

random_state=42,

stratify=y

)

)

# -------------------------
# Hyperparameters
# -------------------------

params={

'n_estimators':[50,100],

'max_depth':[5,10],

'min_samples_split':[2,5],

'min_samples_leaf':[1,2]

}

grid=GridSearchCV(

RandomForestClassifier(

random_state=42

),

params,

cv=3,

n_jobs=-1,

scoring='accuracy'

)

print(
"Training started..."
)

grid.fit(

X_train,
y_train

)

model=grid.best_estimator_

print(
"Best Parameters:"
)

print(
grid.best_params_
)

pickle.dump(

model,

open(
"model.pkl",
"wb"
)

)

print(
"Model Saved Successfully"
)