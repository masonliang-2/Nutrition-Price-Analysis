import pandas as pd
import re
from typing import Optional, Tuple
from dotenv import load_dotenv
import os
import subprocess
from tqdm import tqdm
import requests



# === CONFIGURATION ===
HAMMER_PRODUCT_META_PATH = "hammer-5-csv/hammer-4-product.csv"
HAMMER_PRICE_HISTORY_PATH = "hammer-5-csv/hammer-4-raw.csv"
HAMMER_VALID_OUTPUT_PATH = "hammer_kept_rows.csv"
HAMMER_INVALID_OUTPUT_PATH = "hammer_tossed_rows.csv"


DEBUG = True  # Flip to False to silence debug output

# === HELPER ===

def summarize_dataframe(df, df_name="Unnamed") -> None:
    if not DEBUG:
        return
    print("DataFrame",df_name,"Summary:\n")
    print(f"Shape: {df.shape}\n")
    print(f"Columns: {df.columns.tolist()}\n")
    print(f"Data Types:\n{df.dtypes}\n")
    print(f"Missing Values:\n{df.isnull().sum()}\n")
    print(f"First 5 Rows:\n{df.head()}\n")
    print(f"Summary Statistics:\n{df.describe(include='all')}\n")

# === EXTRACT ===
def load_price_data(price_path) -> pd.DataFrame:
    return pd.read_csv(price_path)

def load_product_metadata(meta_path) -> pd.DataFrame:
    return pd.read_csv(meta_path)

# === TRANSFORM ===
def filter_vendor_products(df_meta, vendor='Walmart') -> pd.DataFrame:
    """Filter products to only include those from a specific vendor."""
    return df_meta[df_meta['vendor'] == vendor]

def join_metadata_and_price(df_metadata, df_price) -> pd.DataFrame:
    return df_price.merge(
        df_metadata,
        left_on='product_id',
        right_on='id',  
        how='inner'
    )
    
def drop_unnecessary_columns(df) -> pd.DataFrame:
    columns_to_keep = [
        'product_id',
        'current_price',
        'concatted',
        'product_name',
        'units',
    ]
    df = df[columns_to_keep].copy()
    df.set_index('concatted', inplace=True)

    return df

def remove_missing_prices(df) -> pd.DataFrame:
    """Remove rows where 'current_price' is NaN or empty."""
    return df[df['current_price'].notna() & (df['current_price'] != '')]

def update_missing_units(df) -> pd.DataFrame:
    """Handle missing units"""
    """Currently the only issue is with product_id 26942823 -- Baby carrots. Looking up the detail_url, then UPC reveals that it is 12oz"""
    df.loc[df['product_id'] == 26942823, 'units'] = '340g'
    return df

def update_current_price_to_numeric(df, save_failures_to_csv=False, output_path = "hammer_price_conversion_failures.csv") -> pd.DataFrame:
    if (save_failures_to_csv):
        # Save original values before any cleanup
        original_prices = df['current_price'].copy()

        # Prepare string-formatted prices for cleaning
        cleaned_prices = (
            df['current_price']
            .astype(str)
            .str.replace(',', '', regex=False)
            .str.strip()
        )

        # Convert to numeric
        df['current_price'] = pd.to_numeric(cleaned_prices, errors='coerce')

        # Find entries that were NOT NaN originally but became NaN
        failed_mask = original_prices.notna() & df['current_price'].isna()

        failed_conversions = df.loc[failed_mask, ['product_id']].copy()
        failed_conversions['original_value'] = original_prices[failed_mask]

        if not failed_conversions.empty:
            if save_failures_to_csv:
                failed_conversions.to_csv(output_path)
                print(f"Failures saved to {output_path}")
            else:
                print("The following `current_price` values could not be converted to numeric:")
                print(failed_conversions)
                
        df = df[df['current_price'].notna()]
        return df
    else:
        df['current_price'] = (
            df['current_price']
            .astype(str)                          # Ensure string type
            .str.replace(',', '', regex=False)   # Remove commas
            .str.strip()                          # Optional: strip whitespace
            .pipe(pd.to_numeric, errors='coerce')  # Convert to float
        )
        df = df[df['current_price'].notna()]
        return df
    
def aggregate_average_price(df) -> pd.DataFrame:
    df = df.reset_index()  # if concatted is currently in the index

    if (DEBUG):
        for col in ['product_name', 'units', 'product_id']:
            inconsistent = df.groupby('concatted')[col].nunique()
            problematic = inconsistent[inconsistent > 1]
            if not problematic.empty:
                print(f"Inconsistencies found in column '{col}':")
                print(problematic)
                
    return df.groupby('concatted', as_index=False).agg({
            'current_price': 'mean',
            'product_name': 'first',
            'units': 'first',
            'product_id': 'first'
        })
 
def extract_units(text: str) -> Optional[Tuple[float, str]]:
    text = text.lower()

    # Define unit patterns and conversion factors (all to grams)
    unit_multipliers = {
        "g": 1,
        "gram": 1,
        "grams": 1,
        "gr": 1,
        "gm": 1,

        "kg": 1000,
        "kilogram": 1000,
        "kilograms": 1000,

        "oz": 28.3495,
        "ounce": 28.3495,
        "ounces": 28.3495,       
        
        "lb": 453.592,
        "pound": 453.592,
        "pounds": 453.592,
    }

    # Regex to extract number + unit
    pattern = re.compile(r'(\d+(?:[\.,]\d+)?)\s*([a-zA-Z]+)')
    matches = pattern.findall(text)
    
    for amount_str, unit in matches:
        unit = unit.lower().rstrip('s')  # remove plural 's'
        amount = float(amount_str.replace(',', '.')) # Normalize comma decimals

        if unit in unit_multipliers:
            standardized = amount * unit_multipliers[unit]
            return (standardized, unit)

    return None  # if no unit matched

def split_by_weight_parsing(df: pd.DataFrame, column: str = 'units') -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Add weight columns for standardized weight and unit
    weights = df[column].apply(extract_units)
    
    df['StandardizedWeight'] = weights.apply(
        lambda x: x[0] if isinstance(x, (list, tuple)) and len(x) > 0 else None
    )
    df['WeightUnit'] = weights.apply(
        lambda x: x[1] if isinstance(x, (list, tuple)) and len(x) > 1 else None
    )

    # Split
    df_valid = df[df['StandardizedWeight'].notna()].copy()
    df_invalid = df[df['StandardizedWeight'].isna()].copy()

    return df_valid, df_invalid

def remove_units_from_name(text: str) -> str:
    cleaned = re.sub(r'\b\d+(?:[\.,]\d+)?\s*[a-zA-Z]+\b', '', text)
    cleaned = re.sub(r'[,\s]+$', '', cleaned)  # remove trailing commas/spaces
    cleaned = re.sub(r'\s{2,}', ' ', cleaned)  # reduce double spaces
    return cleaned.strip()

def standardize_unit_type(unit: str) -> str:
    if(unit is not None):
        unit = unit.lower().strip()
    
    weight_units = {
        "g", 
        "gram", 
        "grams", 
        "gr", 
        "gm", 
        "kg", 
        "kilogram", 
        "kilograms", 
        "oz", 
        "ounce", 
        "ounces", 
        "lb", 
        "pound", 
        "pounds"
    }
    volume_units = {
        "ml", 
        "milliliter", 
        "milliliters", 
        "l", 
        "liter", 
        "liters"
    }

    if unit in weight_units:
        return "g"
    elif unit in volume_units:
        return "ml"
    else:
        return unit
    
def clean_name_column(df: pd.DataFrame, source_col: str = 'product_name') -> pd.DataFrame:
    df['CleanedName'] = (
        df[source_col]
        .apply(remove_units_from_name)
        .str.lower()
        .str.strip()
        .str.replace(',', '', regex=False)
    )
    return df.drop(columns=[source_col])

def clean_name_using_ollama_api(name: str, model: str = "mistral") -> str:
    prompt = f"""
    Simplify the following product name to its generic food type. Remove brand names, marketing, packaging, and preparation details.

    If the product is not a food item, return exactly: not relevant  
    If the product is unclear or ambiguous, return exactly: uncertain

    Example:
    "Aurora canned crushed tomatoes" → "crushed tomatoes"

    Product name: {name}
    """
    
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False  # disables streaming
        }
    )

    if response.status_code != 200:
        print(f"Error: {response.status_code}")
        return "error"

    data = response.json()
    return data.get("response", "").strip()

def clean_name_using_llm(name: str, model: str = "mistral") -> str:
    prompt = f"""
    Simplify the following product name to its generic food type. Remove brand names, marketing, packaging, and preparation details.

    If the product is not a food item, return exactly: not relevant  
    If the product is unclear or ambiguous, return exactly: uncertain

    Example:
    "Aurora canned crushed tomatoes" → "crushed tomatoes"

    Product name: {name}
    """    
    result = subprocess.run(
        ["ollama", "run", model],
        input=prompt.encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    
    output = result.stdout.decode().strip()
    return output

def run_clean_name_llm(df: pd.DataFrame, source_col: str = 'CleanedName',output_col: str = 'CleanedNameLLM') -> pd.DataFrame:
    tqdm.pandas()  # Enables progress bar for .apply

    name_cache = {}

    def clean_name_cached(name: str) -> str:
        if name in name_cache:
            return name_cache[name]
        
        cleaned = clean_name_using_ollama_api(name)
        name_cache[name] = cleaned
        return cleaned

    df[output_col] = df[source_col].progress_apply(clean_name_cached)
    return df

def add_standardized_unit_column(df: pd.DataFrame) -> pd.DataFrame:
    df['StandardizedUnit'] = df['WeightUnit'].apply(standardize_unit_type)
    return df.drop(columns=['WeightUnit'])

def add_price_per_100g_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df['StandardizedWeight'] > 0].copy()
    df['PricePer100g'] = (df['current_price'] / df['StandardizedWeight']) * 100
    df['PricePer100g'] = df['PricePer100g'].round(2)
    return df

def drop_ml_unit_rows(df: pd.DataFrame, unit_col: str = 'StandardizedUnit') -> pd.DataFrame:
    return df[df[unit_col]!= 'ml'].copy()

def clean_llm_output(text: str) -> str:
    if isinstance(text, str):
        text = text.strip()
        if text.startswith('"') and text.endswith('"'):
            text = text[1:-1].strip()
        elif text.startswith("'") and text.endswith("'"):
            text = text[1:-1].strip()
    return text

# === LOAD ===
def load_to_csv(df_summary, output_path):
    df_summary.to_csv(output_path, index=False)

# === MAIN ===
def main():
    # === EXTRACT ===
    print("Extracting data...")
    df_prices = load_price_data(HAMMER_PRICE_HISTORY_PATH)
    df_meta = load_product_metadata(HAMMER_PRODUCT_META_PATH)
    
    # === TRANSFORM ===
    filtered_products = filter_vendor_products(df_meta, vendor='Walmart')
    
    joined_df = join_metadata_and_price(filtered_products, df_prices)
    
    dropped_df = drop_unnecessary_columns(joined_df)
    
    removed_missing_prices_df = remove_missing_prices(dropped_df)
    
    update_missing_units_df = update_missing_units(removed_missing_prices_df)
    
    update_current_price_to_numeric_df = update_current_price_to_numeric(update_missing_units_df, save_failures_to_csv=False)
    
    grouped_avg_price_df = aggregate_average_price(update_current_price_to_numeric_df)
    
    df_valid, df_invalid = split_by_weight_parsing(grouped_avg_price_df, column='units')
    
    print("Successfully parsed weights:", len(df_valid))
    print("Could not parse weights:", len(df_invalid))
        
    df_valid = clean_name_column(df_valid)
    df_invalid = clean_name_column(df_invalid)    
    
    df_valid = add_standardized_unit_column(df_valid)
    df_invalid = add_standardized_unit_column(df_invalid)

    df_valid = add_price_per_100g_column(df_valid)
    df_valid = drop_ml_unit_rows(df_valid)
    
    #df_small = df_valid.sample(2000, random_state=42)

    #df_valid_llm = run_clean_name_llm(df_small, source_col='concatted', output_col='CleanedNameLLM')
    #load_to_csv(df_valid_llm, HAMMER_VALID_OUTPUT_PATH.replace('.csv', '_llm.csv'))
    df_valid_llm_cleaned = pd.read_csv("hammer_llm_generated_names.csv")
    df_valid_llm_cleaned['CleanedNameLLM'] = df_valid_llm_cleaned['CleanedNameLLM'].apply(clean_llm_output)
    df_valid_llm_cleaned.to_csv("hammer_valid_llm_cleaned.csv", index=False)

    df_valid = df_valid.reset_index(drop=True).drop(columns=['units'])
    
    # === LOAD ===

    load_to_csv(df_valid, HAMMER_VALID_OUTPUT_PATH)
    load_to_csv(df_invalid, HAMMER_INVALID_OUTPUT_PATH)


if __name__ == "__main__":
    main()