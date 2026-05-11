import pandas as pd
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_econml_engine():
    print("🧠 Initializing HepaSim EconML (Double Machine Learning) Engine...")

    # 1. Load Data
    try:
        df = pd.read_csv("HepaSim_TrainingData.csv")
    except FileNotFoundError:
        print("❌ Data not found. Run the data pipeline first.")
        return

    # --- THE FIX: Data Sanitization ---
    # EconML cannot do matrix math on missing data (NaNs). 
    # We must drop any patient missing the exact variables we are about to use.
    required_columns = [
        'Liver_Fat_CAP', 'Diet_Carbs_g', 'Moderate_Activity_Mins', 
        'Age', 'BMI', 'HOMA_IR', 'ALT', 'AST', 'Triglycerides'
    ]
    
    initial_rows = len(df)
    df = df.dropna(subset=required_columns)
    dropped_rows = initial_rows - len(df)
    print(f"🧹 Sanitization Complete: Removed {dropped_rows} incomplete patient records.")

    # 2. Define Variables
    Y = df['Liver_Fat_CAP'] # The outcome
    
    treatment_vars = ['Diet_Carbs_g', 'Moderate_Activity_Mins']
    T = df[treatment_vars]  # The interventions
    
    covariates = ['Age', 'BMI', 'HOMA_IR', 'ALT', 'AST', 'Triglycerides']
    X = df[covariates]      # Patient biology

    # 3. Initialize the Microsoft Causal Forest
    print("⚙️ Training Causal Forest DML (Isolating treatment from biology)...")
    est = CausalForestDML(
        model_y=RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        model_t=RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        discrete_treatment=False,
        n_estimators=100,
        random_state=42
    )

    # 4. Fit the Model
    est.fit(Y, T, X=X)
    print("📊 Causal Forest Trained Successfully.")

    # 5. Export
    joblib.dump(est, "hepasim_econml_engine.joblib")
    joblib.dump(covariates, "hepasim_covariates.joblib")
    
    print("✅ Clinical-Grade EconML Engine exported successfully!")

if __name__ == "__main__":
    train_econml_engine()