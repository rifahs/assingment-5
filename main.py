import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


def run_churn_prediction():
    try:
        # Load data
        df = pd.read_csv('Telco-Customer-Churn.csv')

        # 1. Cleaning TotalCharges (Handling Blank Spaces)
        df['TotalCharges'] = df['TotalCharges'].replace(" ", np.nan)
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'])
        df.dropna(subset=['TotalCharges'], inplace=True)

        # Drop ID
        if 'customerID' in df.columns:
            df.drop('customerID', axis=1, inplace=True)

        # 2. Encoding Categorical Features
        le = LabelEncoder()
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = le.fit_transform(df[col])

        # 3. Splitting
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)

        # 4. Scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 5. Model Training & Testing
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "KNN (K=7)": KNeighborsClassifier(n_neighbors=7),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
        }

        print("--- Model Performance Summary ---")
        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            pred = model.predict(X_test_scaled)
            prob = model.predict_proba(X_test_scaled)[:, 1]
            auc = roc_auc_score(y_test, prob)

            print(f"\nModel: {name}")
            print(f"ROC-AUC: {auc:.4f}")
            print(classification_report(y_test, pred))

    except FileNotFoundError:
        print("Error: 'Telco-Customer-Churn.csv' file-ti khuje paoa jayni. File-ti same folder-e rakho.")
    except Exception as e:
        print(f"Error asche: {e}")


if __name__ == "__main__":
    run_churn_prediction()
