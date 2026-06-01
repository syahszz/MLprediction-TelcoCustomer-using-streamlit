import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import os

st.set_page_config(
    page_title="Telco Customer Churn Portal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = "Telco-Customer-Churn.csv"

@st.cache_data
def load_and_clean_data(path):
    if not os.path.exists(path):
        st.error(f"Dataset not found at `{path}`. Please verify your workspace contains the Telco-Customer-Churn.csv file.")
        return None
    
    df = pd.read_csv(path)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(" ", np.nan), errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['tenure'] * df['MonthlyCharges'])
    return df

df_raw = load_and_clean_data(DATA_PATH)

if df_raw is not None:
    @st.cache_resource
    def train_model_pipeline(df):
        X = df.drop(columns=['customerID', 'Churn'])
        y = df['Churn'].map({'Yes': 1, 'No': 0})
        
        num_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
        cat_features = [col for col in X.columns if col not in num_features]
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), num_features),
                ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
            ]
        )
        
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1))
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        return pipeline, metrics, num_features, cat_features

    pipeline, model_metrics, num_features, cat_features = train_model_pipeline(df_raw)

    st.title("⚡ Telco Customer Churn Intelligence Portal")
    st.write("Predict customer churn in real-time using Machine Learning and explore key dataset drivers below.")
    st.divider()

    tab_predict, tab_analytics = st.tabs([
        "🔮 Real-Time Churn Predictor",
        "📊 Analytics & Model Insights"
    ])

    with tab_predict:
        st.subheader("Predict Customer Churn Probability")
        st.write("Adjust the client profile parameters in the left sidebar and see the predicted customer churn risk update in real-time.")

        st.sidebar.markdown("### 👤 Customer Profile Inputs")
        
        st.sidebar.subheader("Demographics")
        gender = st.sidebar.selectbox("Gender", options=["Female", "Male"])
        senior_citizen = st.sidebar.selectbox("Senior Citizen", options=["No", "Yes"])
        senior_val = 1 if senior_citizen == "Yes" else 0
        partner = st.sidebar.selectbox("Has Partner?", options=["No", "Yes"])
        dependents = st.sidebar.selectbox("Has Dependents?", options=["No", "Yes"])
        
        st.sidebar.subheader("Account Details")
        tenure = st.sidebar.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
        contract = st.sidebar.selectbox("Contract Type", options=["Month-to-month", "One year", "Two year"])
        paperless = st.sidebar.selectbox("Paperless Billing?", options=["No", "Yes"])
        payment_method = st.sidebar.selectbox("Payment Method", options=[
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        
        st.sidebar.subheader("Charges ($)")
        monthly_charges = st.sidebar.slider("Monthly Charges", min_value=10.0, max_value=120.0, value=65.0)
        suggested_total = round(tenure * monthly_charges, 2)
        total_charges = st.sidebar.number_input("Total Charges", min_value=0.0, max_value=9000.0, value=float(suggested_total))

        st.sidebar.subheader("Services Subscribed")
        phone_service = st.sidebar.selectbox("Phone Service", options=["No", "Yes"])
        multiple_lines = st.sidebar.selectbox("Multiple Lines", options=["No", "Yes", "No phone service"] if phone_service == "Yes" else ["No phone service"])
        
        internet_service = st.sidebar.selectbox("Internet Service", options=["DSL", "Fiber optic", "No"])
        if internet_service != "No":
            online_security = st.sidebar.selectbox("Online Security", options=["No", "Yes"])
            online_backup = st.sidebar.selectbox("Online Backup", options=["No", "Yes"])
            device_protection = st.sidebar.selectbox("Device Protection", options=["No", "Yes"])
            tech_support = st.sidebar.selectbox("Tech Support", options=["No", "Yes"])
            streaming_tv = st.sidebar.selectbox("Streaming TV", options=["No", "Yes"])
            streaming_movies = st.sidebar.selectbox("Streaming Movies", options=["No", "Yes"])
        else:
            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"

        input_data = pd.DataFrame({
            'gender': [gender],
            'SeniorCitizen': [senior_val],
            'Partner': [partner],
            'Dependents': [dependents],
            'tenure': [tenure],
            'PhoneService': [phone_service],
            'MultipleLines': [multiple_lines],
            'InternetService': [internet_service],
            'OnlineSecurity': [online_security],
            'OnlineBackup': [online_backup],
            'DeviceProtection': [device_protection],
            'TechSupport': [tech_support],
            'StreamingTV': [streaming_tv],
            'StreamingMovies': [streaming_movies],
            'Contract': [contract],
            'PaperlessBilling': [paperless],
            'PaymentMethod': [payment_method],
            'MonthlyCharges': [monthly_charges],
            'TotalCharges': [total_charges]
        })

        prediction_prob = pipeline.predict_proba(input_data)[0][1]

        st.write("")
        st.write("---")
        st.markdown("### 🔮 Churn Prediction Result")
        
        risk_label = "High Churn Risk 🚨" if prediction_prob >= 0.5 else "Low Churn Risk ✅"
        
        col_metric1, col_metric2 = st.columns(2)
        with col_metric1:
            st.metric(label="Predicted Churn Probability", value=f"{prediction_prob * 100:.1f}%")
        with col_metric2:
            st.metric(label="Risk Status", value=risk_label)
        
        st.write("")
        if prediction_prob >= 0.5:
            st.error(f"**Warning**: This customer is flagged with a high probability of churn ({prediction_prob * 100:.1f}%). It is recommended to offer a loyalty promotion or contact the customer to resolve issues.")
        else:
            st.success(f"**Safe**: This customer has a low probability of churn ({prediction_prob * 100:.1f}%). Continue standard engagement.")

    with tab_analytics:
        st.subheader("Data Analysis & Model Insights")
        st.write("Explore general key performance indicators and visualizations of churn drivers.")
        
        total_cust = len(df_raw)
        churn_rate = (df_raw['Churn'] == 'Yes').mean() * 100
        avg_tenure = df_raw['tenure'].mean()
        avg_monthly = df_raw['MonthlyCharges'].mean()
        
        col_c1, col_c2, col_c3, col_c4 = st.columns(4)
        with col_c1:
            st.metric("Total Customers", f"{total_cust:,}")
        with col_c2:
            st.metric("Average Churn Rate", f"{churn_rate:.1f}%")
        with col_c3:
            st.metric("Avg Tenure (Months)", f"{avg_tenure:.1f}")
        with col_c4:
            st.metric("Avg Monthly Charges", f"${avg_monthly:.2f}")

        st.divider()
        
        st.markdown("### 📊 Basic Dataset Visualizations")
        col_vis1, col_vis2 = st.columns(2)
        
        with col_vis1:
            fig_pie = px.pie(
                df_raw, 
                names="Churn", 
                title="Overall Churn Proportion in Dataset",
                color_discrete_sequence=['#06b6d4', '#f43f5e']
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with col_vis2:
            fig_contract = px.histogram(
                df_raw, 
                x="Contract", 
                color="Churn", 
                barmode="group",
                title="Customer Counts by Contract & Churn Status",
                color_discrete_map={'Yes': '#f43f5e', 'No': '#06b6d4'}
            )
            st.plotly_chart(fig_contract, use_container_width=True)

        col_vis3, col_vis4 = st.columns(2)
        
        with col_vis3:
            fig_tenure = px.histogram(
                df_raw, 
                x="tenure", 
                color="Churn", 
                title="Customer Tenure Distribution (Months)",
                color_discrete_map={'Yes': '#f43f5e', 'No': '#06b6d4'}
            )
            st.plotly_chart(fig_tenure, use_container_width=True)
            
        with col_vis4:
            fig_charges = px.histogram(
                df_raw, 
                x="MonthlyCharges", 
                color="Churn", 
                title="Monthly Charges Distribution ($)",
                color_discrete_map={'Yes': '#f43f5e', 'No': '#06b6d4'}
            )
            st.plotly_chart(fig_charges, use_container_width=True)

        st.divider()
        
        st.markdown("### ⚙️ Machine Learning Insights")
        st.write(f"The trained Random Forest model achieved **{model_metrics['accuracy'] * 100:.2f}% validation accuracy**.")
        
        rf_model = pipeline.named_steps['classifier']
        preprocessor = pipeline.named_steps['preprocessor']
        
        cat_encoder = preprocessor.named_transformers_['cat']
        cat_encoded_names = cat_encoder.get_feature_names_out(cat_features)
        
        feature_names = num_features + list(cat_encoded_names)
        importances = rf_model.feature_importances_
        
        imp_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False).head(10)
        
        fig_imp = px.bar(
            imp_df, 
            x="Importance", 
            y="Feature", 
            orientation="h",
            title="Top 10 Most Important Customer Features for Prediction",
            color="Importance",
            color_continuous_scale="Blues"
        )
        fig_imp.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_imp, use_container_width=True)
else:
    st.warning("⚠️ Waiting for a valid `Telco-Customer-Churn.csv` dataset path in the workspace.")
