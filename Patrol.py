import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import mlflow

# Set up the Streamlit app
st.set_page_config(page_title="Crime Data Analysis", layout="wide")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Geographic Analysis", "Temporal Analysis", "Dimensionality Reduction", "Model Performance"])


# Load data
@st.cache
def load_data():
    # Load your data here
    data = pd.read_csv("Crimes_-_2001_to_Present_20251119.csv")
    # Limit the data to the first 10,000 rows
    data = data.dropna()
    return data.head(10000)

data = load_data()

# Ensure the data has the correct column names for latitude and longitude
data = data.rename(columns={'Latitude': 'latitude', 'Longitude': 'longitude'})

# Perform PCA and Clustering
def perform_pca_and_clustering(data):
    # Perform PCA on latitude and longitude
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(data[['latitude', 'longitude']])
    data['PCA1'] = pca_result[:, 0]
    data['PCA2'] = pca_result[:, 1]

    # Perform KMeans clustering
    kmeans = KMeans(n_clusters=3, random_state=42)
    data['Cluster'] = kmeans.fit_predict(data[['PCA1', 'PCA2']])
    return data

data = perform_pca_and_clustering(data)


# Home Page
if page == "Home":
    st.title("Crime Data Analysis")
    st.write("Welcome to the Crime Data Analysis application. Use the sidebar to navigate through different analyses.")

# Geographic Analysis Page
elif page == "Geographic Analysis":
    st.title("Geographic Crime Analysis")
   # Rename columns to match Streamlit's expectations
    #data = data.rename(columns={'Latitude': 'latitude', 'Longitude': 'longitude'})
    st.map(data[['latitude', 'longitude']])

# Temporal Analysis Page
elif page == "Temporal Analysis":
    st.title("Temporal Crime Analysis")
    # Add temporal pattern visualizations here
    st.line_chart(data['Date'].value_counts().sort_index())

# Dimensionality Reduction Page
elif page == "Dimensionality Reduction":
    st.title("Dimensionality Reduction")
    # Add interactive visualizations for PCA or t-SNE
    fig, ax = plt.subplots()
    sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=data, ax=ax)
    st.pyplot(fig)

# Model Performance Page
elif page == "Model Performance":
    st.title("Model Performance Monitoring")
    # Integrate MLflow to display model performance metrics
    st.write("Model performance metrics and logs can be accessed via MLflow.")
    # Example: Display a link to MLflow UI
    st.markdown("[Open MLflow UI](http://localhost:5000)")

