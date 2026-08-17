import pandas as pd
import numpy as np
import time
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)
from core.cleaning import full_pipeline

def create_extreme_dummy_data(num_rows=5000000):
    print(f"\n[1/3] Generating {num_rows:,} rows of extreme e-commerce data...")
    print("This might stress your system's memory, please wait...")
    start_time = time.time()
    
    np.random.seed(42)
    
    order_ids = np.arange(1, num_rows + 1)
    customer_ids = np.random.randint(1000, 500000, size=num_rows)
    
    customer_ages = np.random.normal(loc=30, scale=8, size=num_rows)
    customer_ages = np.clip(customer_ages, 18, 70)
    missing_age_idx = np.random.choice(num_rows, size=int(num_rows * 0.10), replace=False)
    customer_ages[missing_age_idx] = np.nan

    device_types = np.random.choice(["Mobile", "Desktop", "Tablet"], size=num_rows, p=[0.7, 0.2, 0.1])
    categories = np.random.choice(
        ["Wholesale Roasted Beans", "Industrial Espresso Machine", "Barista Accessories", "Filter Papers", "Syrups"], 
        size=num_rows, p=[0.4, 0.05, 0.25, 0.2, 0.1]
    )
    
    country_code = np.full(num_rows, "US") 
    currency = np.full(num_rows, "USD") 
    platform_version = np.full(num_rows, 2.4) 

    secondary_discount_codes = np.random.choice(["XTRA5", "VIP10", np.nan], size=num_rows, p=[0.05, 0.05, 0.90])
    customer_feedback_notes = np.random.choice(["Great product", "Delivery delayed", "Package damaged", np.nan], size=num_rows, p=[0.02, 0.01, 0.01, 0.96])
 
    cart_amounts = np.random.lognormal(mean=4.5, sigma=0.8, size=num_rows) 
    outlier_indices = np.random.choice(num_rows, size=int(num_rows * 0.02), replace=False)
    cart_amounts[outlier_indices] = np.random.uniform(10000, 50000, size=len(outlier_indices))
    
    page_views = np.random.poisson(lam=12, size=num_rows)
    bot_indices = np.random.choice(num_rows, size=int(num_rows * 0.005), replace=False)
    page_views[bot_indices] = np.random.randint(5000, 20000, size=len(bot_indices))

    start_date = np.datetime64('2023-01-01')
    random_days = np.random.randint(0, 365*2, size=num_rows)
    order_dates = start_date + random_days.astype('timedelta64[D]')

    df = pd.DataFrame({
        "order_id": order_ids,
        "order_date": order_dates,
        "customer_id": customer_ids,
        "customer_age": customer_ages,
        "device_type": device_types,
        "product_category": categories,
        "cart_amount": cart_amounts,
        "page_views": page_views,
        "country_code": country_code,
        "currency": currency,
        "platform_version": platform_version,
        "secondary_discount": secondary_discount_codes,
        "feedback_notes": customer_feedback_notes
    })
    
    mem_usage_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"📊 DataFrame Memory Usage: {mem_usage_mb:.2f} MB")
   
    data_dir = os.path.join(PROJECT_ROOT, "data", "sample_datasets")
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, "extreme_ecommerce_sales_en.csv")
    
    print(f"Writing CSV to disk at: {file_path}")
    print("This might take a moment...")
    df.to_csv(file_path, index=False)
    
    end_time = time.time()
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    print(f"✅ Data generation completed! (Duration: {end_time - start_time:.2f} seconds, Size: {file_size_mb:.2f} MB)\n")
    
    return file_path

def test_cleaning_pipeline(file_path):
    print(f"[2/3] Testing the data cleaning pipeline...")
    start_time = time.time()
    
    df_clean, report = full_pipeline(file_path, file_extension="csv")
    
    end_time = time.time()
    
    print(f"✅ Cleaning completed! (Duration: {end_time - start_time:.2f} seconds)\n")
    print("[3/3] PIPELINE REPORT:")
    print(f"Original Shape: {report.get('original_shape')}")
    print(f"Cleaned Shape: {report.get('final_shape')}")
    print(f"Dropped Columns (>50% missing): {report.get('dropped_columns')}")
    print(f"Filled Columns and Methods: {report.get('filled_columns')}")
    print(f"Zero Variance Columns: {report.get('zero_variance_columns')}")
    
    for col, count in report.get('outlier_counts', {}).items():
        print(f"Clipped Outliers in '{col}': {count:,}")

if __name__ == "__main__":
    generated_file_path = create_extreme_dummy_data(num_rows=5000000)
    test_cleaning_pipeline(generated_file_path)