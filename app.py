import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# --- Page Configuration ---
st.set_page_config(
    page_title="Exo-Hunter: AI Exoplanet Classifier",
    page_icon="🪐",
    layout="wide"
)

# --- Load Assets ---
@st.cache_data
def load_assets():
    """Load the trained model, scaler, label encoder, and feature names."""
    model = joblib.load('exoplanet_model.pkl')
    scaler = joblib.load('scaler.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
    feature_names = joblib.load('feature_names.pkl')
    return model, scaler, label_encoder, feature_names

model, scaler, le, feature_names = load_assets()

# --- App Header ---
st.title("🪐 Exo-Hunter: AI-Powered Exoplanet Classifier")
st.markdown("""
This app uses a Random Forest model to classify Kepler Objects of Interest (KOIs). 
Adjust the stellar and planetary parameters in the sidebar to see the model's prediction.
""")

# --- Sidebar for User Inputs ---
st.sidebar.header("Adjust Candidate Parameters")

def user_input_features():
    """Create sliders and number inputs for user to enter data."""
    inputs = {}
    # Create sliders for a subset of important features for the demo
    inputs['koi_score'] = st.sidebar.slider('Confidence Score (koi_score)', 0.0, 1.0, 0.8, 0.01)
    inputs['koi_fpflag_ss'] = st.sidebar.selectbox('Stellar Eclipse Flag', (0, 1))
    inputs['koi_fpflag_nt'] = st.sidebar.selectbox('Not Transit-Like Flag', (0, 1))
    inputs['koi_prad'] = st.sidebar.number_input('Planetary Radius (Earth radii)', min_value=0.1, max_value=200.0, value=1.6, step=0.1)
    inputs['koi_teq'] = st.sidebar.number_input('Equilibrium Temperature (K)', min_value=0, max_value=10000, value=298, step=10)
    inputs['koi_period'] = st.sidebar.number_input('Orbital Period (days)', min_value=0.1, max_value=1000.0, value=30.0, step=1.0)

    # Create a full feature DataFrame with default values (median from training)
    # This is a simplified approach; a more robust way would be to save the median values during training.
    default_values = {feature: 0 for feature in feature_names} # Placeholder
    input_df = pd.DataFrame([default_values])

    # Update the dataframe with user inputs
    for key, value in inputs.items():
        if key in input_df.columns:
            input_df[key] = value

    return input_df

input_df = user_input_features()

# --- Main Panel for Outputs ---
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Prediction")
    if st.button("Classify Candidate", type="primary"):
        # Scale the user input
        input_scaled = scaler.transform(input_df)

        # Make prediction
        prediction_encoded = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)

        # Decode the prediction
        result = le.inverse_transform(prediction_encoded)

        st.write(f"### Disposition: **{result}**")

        if result == 'CONFIRMED':
            st.success("This looks like a confirmed exoplanet! 🥳")
            st.balloons()
        elif result == 'CANDIDATE':
            st.warning("This is a promising candidate worth further investigation. 🤔")
        else:
            st.error("This is likely a false positive. 😥")

        st.write("#### Prediction Confidence:")
        proba_df = pd.DataFrame(prediction_proba, columns=le.classes_)
        st.dataframe(proba_df)

with col2:
    st.subheader("Model Insights: Feature Importance")
    st.markdown("This chart shows the top features the model uses to make its decision.")

    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=feature_importance_df, ax=ax)
    ax.set_title('Top 10 Most Important Features')
    st.pyplot(fig)
