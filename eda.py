import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------
# Load Dataset
# -------------------------

df=pd.read_csv(
"heart.csv"
)

# -------------------------
# EDA Function
# -------------------------

def show_eda():

    st.title(
    "📊 Exploratory Data Analysis"
    )

    tab1,tab2,tab3,tab4=st.tabs(

    [

    "Dataset",
    "Distribution",
    "Correlation",
    "Target"

    ]

    )

# -------------------------
# Dataset
# -------------------------

    with tab1:

        st.subheader(
        "Dataset Preview"
        )

        st.dataframe(
        df.head()
        )

        st.subheader(
        "Dataset Shape"
        )

        st.write(
        df.shape
        )

        st.subheader(
        "Missing Values"
        )

        st.write(
        df.isnull().sum()
        )

# -------------------------
# Distribution
# -------------------------

    with tab2:

        feature=st.selectbox(

        "Select Feature",

        df.columns[:-1]

        )

        fig,ax=plt.subplots()

        ax.hist(
        df[feature],
        bins=20
        )

        ax.set_title(
        feature
        )

        st.pyplot(
        fig
        )

# -------------------------
# Correlation
# -------------------------

    with tab3:

        corr=df.corr()

        fig,ax=plt.subplots(
        figsize=(10,8)
        )

        c=ax.imshow(
        corr
        )

        plt.colorbar(
        c
        )

        plt.xticks(

        range(
        len(corr.columns)
        ),

        corr.columns,

        rotation=90

        )

        plt.yticks(

        range(
        len(corr.columns)
        ),

        corr.columns

        )

        st.pyplot(
        fig
        )

# -------------------------
# Target Distribution
# -------------------------

    with tab4:

        fig,ax=plt.subplots()

        df["target"].value_counts().plot(

        kind='bar',

        ax=ax

        )

        ax.set_title(
        "Heart Disease Distribution"
        )

        ax.set_xlabel(
        "Target"
        )

        st.pyplot(
        fig
        )