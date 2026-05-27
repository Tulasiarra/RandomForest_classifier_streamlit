import streamlit as st
import pandas as pd
import pickle
import numpy as np
import time
import matplotlib.pyplot as plt

from eda import show_eda
from evaluation import show_evaluation

# --------------------------------
# PAGE CONFIG
# --------------------------------

st.set_page_config(

page_title="Random Forest Classification",

page_icon="❤️",

layout="wide"

)

# --------------------------------
# CSS
# --------------------------------

st.markdown("""

<style>

.stApp{

background-color:#F4F7FA;

}

.main-header{

background:linear-gradient(
90deg,
#141E30,
#243B55
);

padding:30px;

border-radius:20px;

text-align:center;

color:white;

margin-bottom:25px;

box-shadow:0px 4px 10px rgba(0,0,0,.15);

}

.card{

background:white;

padding:20px;

border-radius:20px;

box-shadow:0px 2px 8px rgba(0,0,0,.1);

margin-top:10px;

margin-bottom:15px;

}

.result-good{

background:linear-gradient(
90deg,
#11998e,
#38ef7d
);

padding:25px;

border-radius:20px;

font-size:25px;

font-weight:bold;

text-align:center;

color:white;

}

.result-bad{

background:linear-gradient(
90deg,
#CB356B,
#BD3F32
);

padding:25px;

border-radius:20px;

font-size:25px;

font-weight:bold;

text-align:center;

color:white;

}

[data-testid="metric-container"]{

background:white;

padding:15px;

border-radius:15px;

border-left:5px solid #11998e;

box-shadow:0px 2px 8px rgba(0,0,0,.1);

}

[data-testid="stSidebar"]{

background-color:#1F2937;

}

[data-testid="stSidebar"] *{

color:white;

}

</style>

""",unsafe_allow_html=True)

# --------------------------------
# LOAD FILES
# --------------------------------

df=pd.read_csv(
"heart.csv"
)

model=pickle.load(
open(
"model.pkl",
"rb"
)
)

# --------------------------------
# HEADER
# --------------------------------

st.markdown("""

<div class='main-header'>

<h1>❤️ Random Forest Classification Dashboard</h1>

<h4>Heart Disease Prediction System</h4>

<p>Machine Learning | Classification | Hyperparameter Tuned</p>

</div>

""",unsafe_allow_html=True)

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title(
"Navigation"
)

page=st.sidebar.radio(

"",

[
"🏠 Dashboard",
"📊 EDA",
"📈 Model Evaluation",
"🔍 Prediction"
]

)

st.sidebar.markdown("---")

st.sidebar.info("""

Model : Random Forest

Dataset : Heart Dataset

Target : Heart Disease

Algorithm : Classification

""")

# --------------------------------
# DASHBOARD
# --------------------------------

if page=="🏠 Dashboard":

    c1,c2,c3,c4=st.columns(4)

    c1.metric(
    "📄 Rows",
    df.shape[0]
    )

    c2.metric(
    "📑 Columns",
    df.shape[1]
    )

    c3.metric(
    "🧠 Features",
    len(df.columns)-1
    )

    c4.metric(
    "🎯 Classes",
    "2"
    )

    st.markdown("---")

    col1,col2=st.columns(2)

    with col1:

        st.markdown("""

        <div class='card'>

        <h3>📌 Project Information</h3>

        Random Forest combines many decision trees
        and uses majority voting for classification.

        </div>

        """,unsafe_allow_html=True)

    with col2:

        st.markdown("""

        <div class='card'>

        <h3>📈 Model Details</h3>

        Dataset : Heart Disease Dataset<br><br>

        Algorithm : Random Forest Classifier<br><br>

        Problem Type : Classification

        </div>

        """,unsafe_allow_html=True)

    tab1,tab2=st.tabs(
    ["Dataset","Feature Importance"]
    )

    with tab1:

        st.dataframe(
        df.head()
        )

    with tab2:

        importance=model.feature_importances_

        features=df.columns[:-1]

        fig,ax=plt.subplots(
        figsize=(10,5)
        )

        ax.barh(
        features,
        importance
        )

        ax.set_title(
        "Feature Importance"
        )

        st.pyplot(
        fig
        )

# --------------------------------
# EDA
# --------------------------------

elif page=="📊 EDA":

    show_eda()

# --------------------------------
# EVALUATION
# --------------------------------

elif page=="📈 Model Evaluation":

    show_evaluation()

# --------------------------------
# PREDICTION
# --------------------------------

elif page=="🔍 Prediction":

    st.subheader(
    "Patient Information"
    )

    values=[]

    cols=st.columns(2)

    for i,col in enumerate(df.columns[:-1]):

        with cols[i%2]:

            value=st.slider(

            col,

            float(df[col].min()),
            float(df[col].max()),
            float(df[col].mean())

            )

            values.append(
            value
            )

    if st.button(
    "Predict"
    ):

        progress=st.progress(0)

        for i in range(100):

            time.sleep(.01)

            progress.progress(
            i+1
            )

        arr=np.array(
        values
        ).reshape(1,-1)

        pred=model.predict(
        arr
        )

        if pred[0]==0:

            st.markdown("""

            <div class='result-good'>

            ✅ No Heart Disease Detected

            </div>

            """,unsafe_allow_html=True)

            st.balloons()

        else:

            st.markdown("""

            <div class='result-bad'>

            ⚠️ Heart Disease Detected

            </div>

            """,unsafe_allow_html=True)

            st.snow()

        st.success(
        "Prediction Completed"
        )