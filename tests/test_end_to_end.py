import os
import sys
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

from core.cleaning import full_pipeline
from core.test_runner import run_multi_group_comparison
from llm.prompt_builder import build_prompts
from llm.client import generate_interpretation
from llm.validator import passes_fact_check

def run_end_to_end_test():
    print("\n" + "="*50)
    print("🚀 STATGUARD: END-TO-END INTEGRATION TEST")
    print("="*50)
   
    file_path = os.path.join(PROJECT_ROOT, "data", "sample_datasets", "extreme_ecommerce_sales_en.csv")
    print(f"\n[1/5] Loading and cleaning data ({file_path})...")
    
    if not os.path.exists(file_path):
        print(f"❌ ERROR: File not found at {file_path}. Please run test_cleaning.py first to generate the data.")
        return

    df_clean, report = full_pipeline(file_path, file_extension="csv")
    print("✅ Cleaning completed!")
    
    print("\n[2/5] Running statistical engine (ANOVA / Kruskal-Wallis)...")
    groups_dict = {
        "Mobile": df_clean[df_clean['device_type'] == 'Mobile']['cart_amount'].values,
        "Desktop": df_clean[df_clean['device_type'] == 'Desktop']['cart_amount'].values,
        "Tablet": df_clean[df_clean['device_type'] == 'Tablet']['cart_amount'].values
    }
    
    test_result = run_multi_group_comparison(groups_dict, alpha=0.05)
    print(f"✅ Statistics Result: Selected Test -> {test_result['test_selected']} | P-Value -> {test_result['p_value']}")
    
    print("\n[3/5] Generating LLM prompts...")
    hypothesis = "Is there a statistically significant difference in cart amounts among Mobile, Desktop, and Tablet users?"
    system_prompt, user_prompt = build_prompts(test_result, hypothesis)
    print("✅ Prompts generated!")
    
    print("\n[4/5] Sending request to OpenAI API (gpt-4o-mini)...")
    load_dotenv() 
    
    if not os.environ.get("OPENAI_API_KEY"):
        print("❌ ERROR: OPENAI_API_KEY not found in .env file!")
        return
        
    llm_response = generate_interpretation(system_prompt, user_prompt)
    print("✅ LLM Response received!")
    
    print("\n[5/5] Validator: Running LLM hallucination check...")
    actual_p = test_result["p_value"]
    is_valid = passes_fact_check(llm_response, actual_p)
    
    if is_valid:
        print("✅ SECURITY CHECK PASSED: LLM used correct values and stayed within boundaries.")
        print("\n" + "*"*60)
        print("🎯 FINAL APPLICATION OUTPUT (Text to be displayed on UI):")
        print("*"*60 + "\n")
        print(llm_response)
        print("\n" + "*"*60)
    else:
        print("❌ SECURITY BREACH: LLM hallucinated data or wrote the p-value incorrectly/missing!")
        print("Text hidden from user and rejected in the background:\n", llm_response)

if __name__ == "__main__":
    run_end_to_end_test()