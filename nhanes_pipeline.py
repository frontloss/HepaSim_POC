import pandas as pd
import numpy as np
import requests
import os

def build_livertwin_dataset():
    print("🚀 Initializing LiverTwin Data Pipeline...")
    print("🕵️ Connecting to the new CDC Public Data Repository...")
    
    base_url = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
    
    # 🛡️ THE FIX: Updated ALT variable to LBXSATSI (Standard International units)
    datasets = {
        "DEMO_J":   ['SEQN', 'RIDAGEYR', 'RIAGENDR'],                 
        "BMX_J":    ['SEQN', 'BMXBMI', 'BMXWAIST'],                   
        "LUX_J":    ['SEQN', 'LUXCAPM', 'LUXSMED'],                   
        "BIOPRO_J": ['SEQN', 'LBXSATSI', 'LBXSASSI'],                 
        "CBC_J":    ['SEQN', 'LBXPLTSI'],                             
        "GLU_J":    ['SEQN', 'LBXGLU'],                               
        "INS_J":    ['SEQN', 'LBXIN'],                                
        "TRIGLY_J": ['SEQN', 'LBXTR'],                                
        "PAQ_J":    ['SEQN', 'PAD615', 'PAD660'],                     
        "DR1TOT_J": ['SEQN', 'DR1TCARB', 'DR1TTFAT', 'DR1TKCAL']      
    }

    master_df = None

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }

    for file_name, columns in datasets.items():
        url = f"{base_url}{file_name}.xpt"
        temp_file = f"{file_name}.xpt"
        
        print(f"📥 Downloading {file_name}...")
        
        try:
            response = requests.get(url, headers=headers, stream=True)
            
            if response.status_code != 200:
                print(f"❌ File not found on server {file_name}: Status {response.status_code}")
                continue
                
            with open(temp_file, 'wb') as f:
                f.write(response.content)
            
            df = pd.read_sas(temp_file, format='xport')
            df = df[columns]
            
            if master_df is None:
                master_df = df
            else:
                master_df = pd.merge(master_df, df, on='SEQN', how='outer')
                
            os.remove(temp_file)
                
        except Exception as e:
            print(f"❌ Processing Error on {file_name}: {e}")

    if master_df is None or len(master_df) == 0:
        print("🛑 Critical Error: Pipeline failed. Halting.")
        return

    print("✅ All datasets downloaded and merged.")
    
    print("🧹 Cleaning data and renaming columns...")
    # 🛡️ THE FIX: Mapping LBXSATSI to ALT
    rename_map = {
        'SEQN': 'Patient_ID', 'RIDAGEYR': 'Age', 'RIAGENDR': 'Gender_1M_2F',
        'BMXBMI': 'BMI', 'BMXWAIST': 'Waist_Circumference',
        'LUXCAPM': 'Liver_Fat_CAP', 'LUXSMED': 'Liver_Stiffness_kPa',
        'LBXSATSI': 'ALT', 'LBXSASSI': 'AST', 'LBXPLTSI': 'Platelets',
        'LBXGLU': 'Fasting_Glucose_mg_dL', 'LBXIN': 'Fasting_Insulin_uU_mL',
        'LBXTR': 'Triglycerides', 'PAD615': 'Vigorous_Activity_Mins',
        'PAD660': 'Moderate_Activity_Mins', 'DR1TCARB': 'Diet_Carbs_g',
        'DR1TTFAT': 'Diet_Fat_g', 'DR1TKCAL': 'Diet_Total_kCal'
    }
    master_df.rename(columns=rename_map, inplace=True)

    print("🧮 Calculating FIB-4 and HOMA-IR scores...")
    master_df['FIB4_Score'] = (master_df['Age'] * master_df['AST']) / (master_df['Platelets'] * np.sqrt(master_df['ALT']))
    master_df['HOMA_IR'] = (master_df['Fasting_Glucose_mg_dL'] * master_df['Fasting_Insulin_uU_mL']) / 405

    print("🗑️ Removing missing values...")
    master_df.dropna(subset=['Liver_Fat_CAP', 'Liver_Stiffness_kPa', 'FIB4_Score', 'HOMA_IR'], inplace=True)
    
    cols_to_fill = ['Vigorous_Activity_Mins', 'Moderate_Activity_Mins', 'Diet_Carbs_g', 'Diet_Fat_g', 'Diet_Total_kCal']
    for col in cols_to_fill:
        master_df[col] = master_df[col].fillna(master_df[col].median())

    output_filename = "LiverTwin_TrainingData.csv"
    master_df.to_csv(output_filename, index=False)
    print(f"💾 Saved successfully as '{output_filename}'! Records: {len(master_df)}")

if __name__ == "__main__":
    build_livertwin_dataset()