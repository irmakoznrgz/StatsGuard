import numpy as np
from scipy import stats
from typing import Dict

from core.assumptions import check_normality, check_variance_homogeneity

def run_two_group_comparison(group1: np.ndarray, group2: np.ndarray, 
                             group1_name: str = "Group 1", group2_name: str = "Group 2", 
                             alpha: float = 0.05) -> Dict:

    g1_clean = np.asarray(group1)[~np.isnan(group1)]
    g2_clean = np.asarray(group2)[~np.isnan(group2)]

    normality_g1 = check_normality(g1_clean, alpha)
    normality_g2 = check_normality(g2_clean, alpha)
    homogeneity = check_variance_homogeneity(g1_clean, g2_clean, alpha)
    
    is_normal = normality_g1["is_normal"] and normality_g2["is_normal"]
    is_homogeneous = homogeneity["is_homogeneous"]
    
    if is_normal and is_homogeneous:
        test_name = "Independent T-Test"
        stat, p = stats.ttest_ind(g1_clean, g2_clean, equal_var=True)
        
    elif is_normal and not is_homogeneous:
        test_name = "Welch's T-Test"
        stat, p = stats.ttest_ind(g1_clean, g2_clean, equal_var=False)
        
    else:
        test_name = "Mann-Whitney U Test"
        stat, p = stats.mannwhitneyu(g1_clean, g2_clean, alternative='two-sided')
   
    mean_g1 = np.mean(g1_clean) if len(g1_clean) > 0 else 0
    mean_g2 = np.mean(g2_clean) if len(g2_clean) > 0 else 0
    mean_diff = mean_g1 - mean_g2
    
    return {
        "analysis_type": "Two Group Comparison (A/B Test)",
        "test_selected": test_name,
        "is_statistically_significant": bool(p < alpha),
        "p_value": float(p),
        "test_statistic": float(stat),
        "group_means": {
            group1_name: float(mean_g1),
            group2_name: float(mean_g2)
        },
        "mean_difference": float(mean_diff),
        "assumptions_report": {
            f"Normality ({group1_name})": normality_g1["is_normal"],
            f"Normality ({group2_name})": normality_g2["is_normal"],
            "Variance Homogeneity": homogeneity["is_homogeneous"]
        }
    }

def run_multi_group_comparison(groups_dict: Dict[str, np.ndarray], alpha: float = 0.05) -> Dict:
   
    cleaned_groups = {}
    normality_reports = {}
    all_normal = True
   
    for name, data in groups_dict.items():
        clean_data = np.asarray(data)[~np.isnan(data)]
        if len(clean_data) > 0:
            cleaned_groups[name] = clean_data
            norm_result = check_normality(clean_data, alpha)
            normality_reports[f"Normality ({name})"] = norm_result["is_normal"]
            if not norm_result["is_normal"]:
                all_normal = False
                
    group_arrays = list(cleaned_groups.values())
    
    homogeneity = check_variance_homogeneity(*group_arrays, alpha=alpha)
    is_homogeneous = homogeneity["is_homogeneous"]
   
    if all_normal and is_homogeneous:
        test_name = "One-Way ANOVA"
        stat, p = stats.f_oneway(*group_arrays)
    else:
        test_name = "Kruskal-Wallis H Test"
        stat, p = stats.kruskal(*group_arrays)
  
    group_means = {name: float(np.mean(data)) for name, data in cleaned_groups.items()}
   
    assumptions_report = normality_reports.copy()
    assumptions_report["Variance Homogeneity"] = is_homogeneous
    
    return {
        "analysis_type": "Multi-Group Comparison",
        "test_selected": test_name,
        "is_statistically_significant": bool(p < alpha),
        "p_value": float(p),
        "test_statistic": float(stat),
        "group_means": group_means,
        "assumptions_report": assumptions_report
    }

def run_correlation_analysis(col1: np.ndarray, col2: np.ndarray, 
                             col1_name: str = "Variable 1", col2_name: str = "Variable 2", 
                             alpha: float = 0.05) -> Dict:
    
    valid_mask = ~np.isnan(col1) & ~np.isnan(col2)
    c1_clean = np.asarray(col1)[valid_mask]
    c2_clean = np.asarray(col2)[valid_mask]
    
    if len(c1_clean) < 3:
        raise ValueError("Not enough valid data points for correlation.")
        
    normality_c1 = check_normality(c1_clean, alpha)
    normality_c2 = check_normality(c2_clean, alpha)
    
    is_normal = normality_c1["is_normal"] and normality_c2["is_normal"]
    
    if is_normal:
        test_name = "Pearson Correlation"
        stat, p = stats.pearsonr(c1_clean, c2_clean)
    else:
        test_name = "Spearman Rank Correlation"
        stat, p = stats.spearmanr(c1_clean, c2_clean)
        
    return {
        "analysis_type": "Correlation Analysis",
        "test_selected": test_name,
        "is_statistically_significant": bool(p < alpha),
        "p_value": float(p),
        "test_statistic": float(stat),
        "correlation_coefficient": float(stat), 
        "assumptions_report": {
            f"Normality ({col1_name})": normality_c1["is_normal"],
            f"Normality ({col2_name})": normality_c2["is_normal"]
        }
    }