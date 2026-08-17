import re

def passes_fact_check(llm_output: str, actual_p_value: float, tolerance: float = 0.01) -> bool:
    """
    LLM çıktısındaki p-değerini Regex ile arar ve gerçek değerle kıyaslar.
    """
    # "p = 0.04", "p-değeri 0.045", "p<0.05" gibi formatları yakalamak için
    pattern = r"p\s*(?:=|<|>|:|-değeri)?\s*([0-9]*\.?[0-9]+)"
    matches = re.findall(pattern, llm_output.lower())
    
    if not matches:
        return False # LLM metinde p-değerinden hiç bahsetmediyse reddet
        
    for match in matches:
        claimed_p = float(match)
        if abs(claimed_p - actual_p_value) > tolerance:
            return False # LLM halüsinasyon gördü (yanlış rakam verdi)
            
    return True