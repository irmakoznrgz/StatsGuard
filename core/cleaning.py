import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any

def load_and_inspect_data(uploaded_file: Any, file_extension: str) -> pd.DataFrame:
    try:
        if file_extension == "csv":
            df = pd.read_csv(uploaded_file, on_bad_lines="skip")
        elif file_extension in ["xls", "xlsx"]:
            df = pd.read_excel(uploaded_file)
        else:
            raise ValueError("Unsupported file format. Please upload CSV or Excel.")
    
        df.columns = df.columns.str.strip().str.lower()
        return df

    except Exception as e:
        raise RuntimeError(f"Data loading failed: {str(e)}")

def detect_variable_types(df: pd.DataFrame, categorical_threshold: int = 15) -> Dict[str, list]:
    """
    Kolonları veri tipine ve benzersiz değer sayısına göre otomatik etiketler.
    """
    types_report = {"categorical": [], "continuous": []}
    
    for col in df.columns:
        # Eğer veri tipi object, string veya category ise kesinlikle kategoriktir
        if df[col].dtype == 'object' or pd.api.types.is_categorical_dtype(df[col]):
            types_report["categorical"].append(col)
        
        # Eğer sayısal ise, benzersiz değer sayısına bak (Örn: 1-5 yıldız puanı veya 0-1)
        elif pd.api.types.is_numeric_dtype(df[col]):
            unique_count = df[col].nunique()
            if unique_count < categorical_threshold:
                types_report["categorical"].append(col)
            else:
                types_report["continuous"].append(col)
                
    return types_report

def handle_missing_and_types(df: pd.DataFrame, drop_threshold: float = 0.5) -> Tuple[pd.DataFrame, Dict]:
    df_cleaned = df.copy()
    report = {"dropped_columns": [], "filled_columns": {}}
    
    for col in df_cleaned.columns:
        missing_ratio = df_cleaned[col].isnull().mean()
        if missing_ratio > drop_threshold:
            df_cleaned.drop(columns=[col], inplace=True)
            report["dropped_columns"].append(col)
            continue
        
        if missing_ratio > 0:
            if pd.api.types.is_numeric_dtype(df_cleaned[col]):
                median_val = df_cleaned[col].median()
                df_cleaned[col] = df_cleaned[col].fillna(median_val)
                report["filled_columns"][col] = "median"
            else:
                mode_val = df_cleaned[col].mode()[0] if not df_cleaned[col].mode().empty else "Unknown"
                df_cleaned[col] = df_cleaned[col].fillna(mode_val)
                report["filled_columns"][col] = "mode"

    return df_cleaned, report

def detect_and_handle_outliers(df: pd.DataFrame, method: str = "iqr") -> Tuple[pd.DataFrame, Dict]:
    df_out = df.copy()
    outlier_report = {"zero_variance_columns": [], "skipped_categorical_numeric": [], "outlier_counts": {}}

    numeric_cols = df_out.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        unique_count = df_out[col].nunique()
       
        if unique_count <= 1:
            outlier_report["zero_variance_columns"].append(col)
            continue
        
        if unique_count <= 10:
            outlier_report["skipped_categorical_numeric"].append(col)
            continue
   
        Q1 = df_out[col].quantile(0.25)
        Q3 = df_out[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
     
        outliers = ((df_out[col] < lower_bound) | (df_out[col] > upper_bound)).sum()
        
        if outliers > 0:
            outlier_report["outlier_counts"][col] = int(outliers)
            df_out[col] = df_out[col].clip(lower=lower_bound, upper=upper_bound)
            
    return df_out, outlier_report

def full_pipeline(uploaded_file: Any, file_extension: str) -> Tuple[pd.DataFrame, Dict]:
    pipeline_report = {}

    df_raw = load_and_inspect_data(uploaded_file, file_extension)
    pipeline_report["original_shape"] = df_raw.shape
 
    # Yeni eklenen etiketleyici
    variable_types = detect_variable_types(df_raw)
    pipeline_report["variable_types"] = variable_types

    df_clean, missing_report = handle_missing_and_types(df_raw)
    pipeline_report.update(missing_report)
   
    df_final, outlier_report = detect_and_handle_outliers(df_clean)
    pipeline_report.update(outlier_report)
    
    pipeline_report["final_shape"] = df_final.shape
    
    return df_final, pipeline_report