import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import itertools
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="HepaSim CDSS", page_icon="🧬", layout="wide")

# --- SIDEBAR: API CONFIGURATION ---
with st.sidebar:
    st.header("⚙️ System Config")
    groq_api_key = st.text_input("Groq API Key (For Agentic Safety Check)", type="password")
    st.caption("Required to run the System 2 LangChain review board via Groq's LPU.")

# --- LOAD CAUSAL ENGINE (ECONML ONLY) ---
@st.cache_resource
def load_econml():
    model = joblib.load("hepasim_econml_engine.joblib")
    x_feats = joblib.load("hepasim_covariates.joblib")
    return model, x_feats

try:
    model, feature_names = load_econml()
except FileNotFoundError:
    st.error("Model not found. Run train_hepasim.py first.")
    st.stop()

# --- CAUSAL OPTIMIZATION ENGINE (ECONML MATH) ---
def run_ai_optimizer(model, X_patient, current_carbs, current_activity, current_cap):
    carbs_range = range(20, 301, 10)
    activity_range = range(0, 301, 15)
    
    grid = list(itertools.product(carbs_range, activity_range))
    T1_grid = pd.DataFrame(grid, columns=['Diet_Carbs_g', 'Moderate_Activity_Mins'])
    
    X_rep = pd.concat([X_patient]*len(T1_grid), ignore_index=True)
    T0_rep = pd.DataFrame([[current_carbs, current_activity]] * len(T1_grid), columns=['Diet_Carbs_g', 'Moderate_Activity_Mins'])
    
    effects = model.effect(X_rep, T0=T0_rep, T1=T1_grid)
    T1_grid['Predicted_CAP'] = current_cap + effects
    
    target_tier = ""
    viable_options = T1_grid[T1_grid['Predicted_CAP'] < 238].copy()
    
    if not viable_options.empty:
        target_tier = "Full Reversal (S0)"
    else:
        if current_cap >= 260:
            viable_options = T1_grid[T1_grid['Predicted_CAP'] < 260].copy()
            if not viable_options.empty:
                target_tier = "Disease Downgrade (S2/S3 to S1)"
                
    if viable_options.empty:
        return None, "Pharma/Specialist Required"
            
    viable_options['Friction'] = (abs(viable_options['Diet_Carbs_g'] - current_carbs) / 300) + \
                                 (abs(viable_options['Moderate_Activity_Mins'] - current_activity) / 300)
                                  
    best_option = viable_options.loc[viable_options['Friction'].idxmin()]
    return best_option, target_tier

# --- AGENTIC REVIEW FUNCTION (POWERED BY GROQ) ---
def run_agentic_safety_check(api_key, baseline_str, prescription_str):
    # Using Llama 3 70B via Groq for high-speed clinical reasoning
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1, api_key=api_key)
    
    safety_prompt = PromptTemplate(
        input_variables=["baseline", "prescription"],
        template="""
        You are a Hepatology Safety AI. Check the proposed lifestyle prescription against the patient's baseline biology for severe safety contraindications based on AASLD guidelines.
        Do NOT calculate liver fat. Focus on metabolic and cardiovascular safety.
        
        BASELINE: {baseline}
        PROPOSED INTERVENTION: {prescription}

        If SAFE: Output strictly: "✅ AGENT APPROVED: The metabolic pathway is clinically safe for this phenotype."
        If UNSAFE: Output strictly: "🛑 AGENT OVERRIDE: [1 sentence explaining the risk and suggesting a boundary]."
        """
    )
    chain = safety_prompt | llm | StrOutputParser()
    return chain.invoke({"baseline": baseline_str, "prescription": prescription_str})


# --- HEADER ---
st.title("🧬 HepaSim: Causal Digital Twin")
st.markdown("*Dual-Engine Clinical Decision Support System (EconML + Agentic Review)*")
st.divider()

col1, col2 = st.columns([1, 1.5])

# --- COLUMN 1: DOCTOR INPUTS ---
with col1:
    st.header("📋 Patient EHR Import")
    
    age = st.number_input("Age", value=45)
    bmi = st.number_input("BMI", value=32.5)
    homa_ir = st.number_input("HOMA-IR (Insulin Resistance)", value=3.2)
    alt = st.number_input("ALT (Enzyme)", value=55)
    ast = st.number_input("AST (Enzyme)", value=42)
    triglycerides = st.number_input("Triglycerides", value=180)
    current_cap = st.number_input("Current Liver Fat CAP (dB/m)", value=311)
    
    st.divider()
    st.header("💊 Clinical Intervention")
    
    current_carbs = 300
    target_carbs = st.slider("Target Daily Carbohydrates (g)", min_value=10, max_value=400, value=current_carbs)
    current_activity = 30
    target_activity = st.slider("Target Moderate Activity (Mins/Week)", min_value=0, max_value=300, value=current_activity)

    st.divider()
    
    X_patient = pd.DataFrame([[age, bmi, homa_ir, alt, ast, triglycerides]], columns=feature_names)
    if st.button("✨ Run AI Optimizer", use_container_width=True):
        with st.spinner("Mapping Treatment Response Surface..."):
            optimal, tier = run_ai_optimizer(model, X_patient, current_carbs, current_activity, current_cap)
            
            if optimal is not None:
                if "S0" in tier:
                    st.success(f"**Optimal Found ({tier}):** Prescribe **{int(optimal['Diet_Carbs_g'])}g Carbs** and **{int(optimal['Moderate_Activity_Mins'])} mins Activity**.")
                else:
                    st.warning(f"**Partial Found ({tier}):** Reversal unlikely. To downgrade to S1, prescribe **{int(optimal['Diet_Carbs_g'])}g Carbs** and **{int(optimal['Moderate_Activity_Mins'])} mins Activity**.")
            else:
                st.error("⚠️ Lean NAFLD / Severe Phenotype. Lifestyle insufficient. Recommend genetic screening or pharmacology.")

# --- COLUMN 2: AI SIMULATION ---
with col2:
    st.header("🩻 Digital Twin Simulation")
    
    T0 = pd.DataFrame([[current_carbs, current_activity]], columns=['Diet_Carbs_g', 'Moderate_Activity_Mins'])
    T1 = pd.DataFrame([[target_carbs, target_activity]], columns=['Diet_Carbs_g', 'Moderate_Activity_Mins'])
    
    effect = model.effect(X_patient, T0=T0, T1=T1)[0]
    lower_bound, upper_bound = model.effect_interval(X_patient, T0=T0, T1=T1, alpha=0.05)
    
    simulated_cap = current_cap + effect
    
    sim_color = '#2ecc71' if effect < 0 else '#e74c3c'
    delta_str = f"{effect:.0f} dB/m" if effect < 0 else f"+{effect:.0f} dB/m"
    
    m1, m2, m3 = st.columns(3)
    m1.metric("Current CAP", f"{current_cap} dB/m")
    m2.metric("Simulated CAP", f"{simulated_cap:.0f} dB/m", delta=delta_str, delta_color="inverse")
    
    if simulated_cap < 238: status = "S0 (Normal)"
    elif simulated_cap < 260: status = "S1 (Mild)"
    else: status = "S2/S3 (Severe)"
    m3.metric("Predicted Grade", status)

    # Agentic Safety Review using Groq
    if groq_api_key:
        baseline_str = f"BMI: {bmi}, HOMA-IR: {homa_ir}, Triglycerides: {triglycerides}"
        prescription_str = f"Carbs: {target_carbs}g, Activity: {target_activity} mins"
        with st.spinner("Agentic Review Board auditing..."):
            try:
                verdict = run_agentic_safety_check(groq_api_key, baseline_str, prescription_str)
                if "✅" in verdict: st.success(verdict)
                else: st.error(verdict)
            except Exception as e:
                st.warning(f"Agentic API Error: {e}")
    else:
        st.info("Provide Groq API Key in sidebar to enable Agentic Safety Guardrail.")

    # Confidence Interval Plot
    st.markdown("### 95% Confidence Interval (EconML)")
    fig, ax = plt.subplots(figsize=(8, 1.5))
    ax.errorbar(x=effect, y=0, xerr=[[effect - lower_bound[0]], [upper_bound[0] - effect]], 
                fmt='o', color='white', ecolor=sim_color, elinewidth=4, capsize=8, markersize=10)
    ax.axvline(x=0, color='grey', linestyle='--')
    ax.set_yticks([])
    ax.set_xlabel("Predicted Change in Liver Fat")
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')
    ax.xaxis.label.set_color('white')
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('white')
    st.pyplot(fig)

    # Clinical Prescription Output
    st.markdown("### 📝 Dynamic Clinical Prescription")
    if homa_ir > 2.5 and target_carbs < 100:
        st.info("**Protocol:** Ketogenic / Low-Carbohydrate\n\n**Foods:** Avocados, Olive Oil, Salmon, Eggs, Cauliflower.\n\n**Timeline:** 12-16 weeks\n\n**Rationale:** High insulin resistance requires strict carb restriction.")
    elif triglycerides > 150:
        st.info("**Protocol:** Mediterranean / Balanced\n\n**Foods:** Lean Chicken, White Fish, Quinoa, Lentils, Mixed Nuts.\n\n**Timeline:** 24-36 weeks\n\n**Rationale:** Elevated lipids require a heart-healthy, high-fiber approach.")
    else:
        st.info("**Protocol:** Standard Caloric Deficit\n\n**Foods:** Balanced whole foods, lean proteins, complex carbs.\n\n**Timeline:** 16-24 weeks\n\n**Rationale:** General metabolic maintenance.")