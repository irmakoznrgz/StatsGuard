import numpy as np
from scipy import stats
from typing import Dict

def check_normality(data: np.ndarray, alpha: float = 0.05) -> Dict:
    clean_data = np.asarray(data)[~np.isnan(data)]
    
    if len(clean_data) < 3:
        return {"is_normal": False, "p_value": 0.0, "test_statistic": 0.0}
    
    mean_val = np.mean(clean_data)
    std_val = np.std(clean_data, ddof=1)
    
    if std_val == 0:
        return {"is_normal": False, "p_value": 0.0, "test_statistic": 0.0}
        
    standardized_data = (clean_data - mean_val) / std_val
   
    stat, p = stats.kstest(standardized_data, 'norm')
    
    return {
        "is_normal": bool(p > alpha),
        "p_value": float(p),
        "test_statistic": float(stat)
    }

def check_variance_homogeneity(*groups, alpha: float = 0.05) -> Dict:
    clean_groups = [np.asarray(g)[~np.isnan(g)] for g in groups]
  
    stat, p = stats.levene(*clean_groups)
    
    return {
        "is_homogeneous": bool(p > alpha),
        "p_value": float(p),
        "test_statistic": float(stat)
    }