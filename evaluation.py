import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import(
train_test_split
)

from sklearn.metrics import(

accuracy_score,
precision_score,
recall_score,
f1_score,
confusion_matrix,
classification_report

)

# -------------------------
# Load Files
# -------------------------

df=pd.read_csv(
"heart.csv"
)

model=pickle.load(

open(
"model.pkl",
"rb"
)

)

# -------------------------
# Evaluation Function
# -------------------------

def show_evaluation():

    X=df.drop(
    "target",
    axis=1
    )

    y=df["target"]

    X_train,X_test,y_train,y_test=(

    train_test_split(

    X,
    y,

    test_size=.2,

    random_state=42,

    stratify=y

    )

    )

    pred=model.predict(
    X_test
    )

# -------------------------
# Metrics
# -------------------------

    accuracy=accuracy_score(
    y_test,
    pred
    )

    precision=precision_score(
    y_test,
    pred
    )

    recall=recall_score(
    y_test,
    pred
    )

    f1=f1_score(
    y_test,
    pred
    )

    c1,c2,c3,c4=st.columns(4)

    c1.metric(
    "Accuracy",
    round(accuracy,3)
    )

    c2.metric(
    "Precision",
    round(precision,3)
    )

    c3.metric(
    "Recall",
    round(recall,3)
    )

    c4.metric(
    "F1 Score",
    round(f1,3)
    )

# -------------------------
# Confusion Matrix
# -------------------------

    st.subheader(
    "📌 Confusion Matrix"
    )

    cm=confusion_matrix(
    y_test,
    pred
    )

    fig,ax=plt.subplots(
    figsize=(6,5)
    )

    c=ax.imshow(
    cm
    )

    plt.colorbar(
    c
    )

    ax.set_xlabel(
    "Predicted"
    )

    ax.set_ylabel(
    "Actual"
    )

    ax.set_xticks(
    [0,1]
    )

    ax.set_yticks(
    [0,1]
    )

    ax.set_xticklabels(
    ["No Disease","Disease"]
    )

    ax.set_yticklabels(
    ["No Disease","Disease"]
    )

    for i in range(2):

        for j in range(2):

            ax.text(

            j,
            i,

            str(
            cm[i,j]
            ),

            ha='center',
            va='center',
            fontsize=15,
            fontweight='bold'

            )

    st.pyplot(
    fig
    )

# -------------------------
# Classification Report
# -------------------------

    st.subheader(
    "📋 Classification Report"
    )

    report=classification_report(

    y_test,
    pred,

    output_dict=True

    )

    report_df=pd.DataFrame(
    report
    ).transpose()

    report_df=report_df.round(
    3
    )

    st.dataframe(
    report_df,
    use_container_width=True
    )

# -------------------------
# Feature Importance
# -------------------------

    st.subheader(
    "📈 Feature Importance"
    )

    importance=model.feature_importances_

    features=X.columns

    fig,ax=plt.subplots(
    figsize=(10,5)
    )

    ax.barh(
    features,
    importance
    )

    st.pyplot(
    fig
    )

# -------------------------
# Hyperparameters
# -------------------------

    st.subheader(
    "⚙️ Best Hyperparameters"
    )

    st.write(
    model.get_params()
    )

# -------------------------
# Model Insight
# -------------------------

    st.info("""

Random Forest uses multiple decision trees and combines their outputs.

Advantages:

✔ Better accuracy

✔ Less overfitting

✔ Handles nonlinear data

✔ Robust to noise

""")