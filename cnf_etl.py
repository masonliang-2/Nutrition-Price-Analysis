import pandas as pd
import re


# === CONFIGURATION ===
CNF_DIR = "cnf-fcen-csv"
DEBUG = True

FOOD_NAME_PATH = f"{CNF_DIR}/FOOD NAME.csv"
NUTRIENT_AMOUNT_PATH = f"{CNF_DIR}/NUTRIENT AMOUNT.csv"
NUTRIENT_NAME_PATH = f"{CNF_DIR}/NUTRIENT NAME.csv"
CONVERSION_FACTOR_PATH = f"{CNF_DIR}/CONVERSION FACTOR.csv"
MEASURE_NAME_PATH = f"{CNF_DIR}/MEASURE NAME.csv"
YIELD_NAME_PATH = f"{CNF_DIR}/YIELD NAME.csv"
YIELD_AMOUNT_PATH = f"{CNF_DIR}/YIELD AMOUNT.csv"

OUTPUT_PATH = "cnf_nutrients_wide.csv"

# === EXTRACT ===
def load_food_name() -> pd.DataFrame:
    return pd.read_csv(FOOD_NAME_PATH,encoding="ISO-8859-1")

def load_nutrient_amount() -> pd.DataFrame:
    return pd.read_csv(NUTRIENT_AMOUNT_PATH,encoding="ISO-8859-1")

def load_nutrient_name() -> pd.DataFrame:
    return pd.read_csv(NUTRIENT_NAME_PATH,encoding="ISO-8859-1")

def load_conversion_factor() -> pd.DataFrame:
    return pd.read_csv(CONVERSION_FACTOR_PATH,encoding="ISO-8859-1")

def load_measure_name() -> pd.DataFrame:
    return pd.read_csv(MEASURE_NAME_PATH,encoding="ISO-8859-1")

def load_yield_name() -> pd.DataFrame:
    return pd.read_csv(YIELD_NAME_PATH,encoding="ISO-8859-1")

def load_yield_amount() -> pd.DataFrame:
    return pd.read_csv(YIELD_AMOUNT_PATH,encoding="ISO-8859-1")

# === TRANSFORM ===

def drop_unnecessary_columns_nutrient(df: pd.DataFrame) -> pd.DataFrame:
    columns_to_keep = [
        "FoodID",
        "FoodDescription",
        "NutrientName",
        "NutrientValue",
        "NutrientUnit"
    ]
    df = df[columns_to_keep].copy()
    df.set_index('FoodID', inplace=True)

    return df

def pivot_nutrients_wide(df: pd.DataFrame) -> pd.DataFrame:
    # Step 1: Build mapping of NutrientName -> Unit
    unit_map = (
        df.dropna(subset=['NutrientUnit'])  # drop rows where Unit is missing
          .drop_duplicates(subset=['NutrientName'])  # get one entry per nutrient
          .set_index('NutrientName')['NutrientUnit']
          .to_dict()
    )

    # Step 2: Pivot wider (nutrients become columns)
    wide_df = df.pivot_table(
        index=['FoodID', 'FoodDescription'],
        columns='NutrientName',
        values='NutrientValue',
        aggfunc='first'
    )

    # Step 3: Rename columns to include units
    wide_df.columns = [f"{col} ({unit_map.get(col, '')})" for col in wide_df.columns]

    # Step 4: Reset index to get FoodID and FoodDescription back as columns
    wide_df.reset_index(inplace=True)

    return wide_df

def normalize_food_description(text: str) -> str:
    
    return text.lower().strip().replace(',', '')

def normalize_food_name(text: str) -> str:
    # Lowercase, strip, and remove unwanted keywords
    to_remove = [
        "raw", 
        "cooked", 
        "boiled", 
        "grilled", 
        "steamed", 
        "roasted",
        "baked",
        "fried",
        "fresh",
        "dried",
        "canned",
        "frozen",
        "sliced",
        "chopped",
        "minced",
        "pureed",
        "ground",
        "peeled",
        "shredded",
        "cubed",
        "whole",
        "pieces",
        "chunks",
        "strips",
        "braised",
        "sautéed",
        "fast foods",
        "game meat",
        "grains",
        "snacks",
        "sweets",
    ]
    text = text.lower()
    for word in to_remove:
        text = text.replace(f", {word}", "")  # Match ", raw"
        text = text.replace(f" {word}", "")   # Match " raw"
    return text.strip()

def merge_yield_into_final(df_base: pd.DataFrame, yield_df: pd.DataFrame) -> pd.DataFrame:

    df_merged = df_base.merge(
        yield_df[["FoodID", "YieldAmount"]],
        on="FoodID",
        how="left"
    )
    df_merged["YieldAmount"] = df_merged["YieldAmount"].fillna(100)
    return df_merged


def merge_conversion_intermediate(conv_df: pd.DataFrame, measure_df: pd.DataFrame) -> pd.DataFrame:
    return (
        conv_df
        .merge(measure_df, on='MeasureID', how='left')
        [['FoodID', 'ConversionFactorValue', 'MeasureDescription']]
    )

def merge_conversion_into_final(df_base: pd.DataFrame, conversion_info_df: pd.DataFrame) -> pd.DataFrame:

    return df_base.merge(conversion_info_df, on='FoodID', how='left')

def group_and_filter_by_exact_measure(df: pd.DataFrame) -> pd.DataFrame:
    pattern = re.compile(r'\b\d+(g)\b', flags=re.IGNORECASE)

    def is_exact_measure(text: str) -> bool:
        return bool(pattern.search(str(text)))

    # Mark rows with valid measure
    df["__valid_measure__"] = df["MeasureDescription"].apply(is_exact_measure)

    # Group by FoodDescription, keep first valid match only
    filtered_df = (
        df[df["__valid_measure__"]]
        .groupby("FoodDescription", as_index=False)
        .first()
    )

    return filtered_df.drop(columns="__valid_measure__")

# === LOAD ===
def load_to_csv(df_summary: pd.DataFrame, output_path: str) -> None:
    df_summary.to_csv(output_path, index=False)
    
# === MAIN ===
def main():
    food_df = load_food_name()
    nutrient_amount_df = load_nutrient_amount()
    nutrient_name_df = load_nutrient_name()
    conv_factor_df = load_conversion_factor()
    measure_df = load_measure_name()
    yield_df = load_yield_name()
    yield_amount_df = load_yield_amount()

    # === JOIN basic CNF info ===
    nutrients_joined_df = (
        nutrient_amount_df
        .merge(nutrient_name_df, on='NutrientID', how='left')
        .merge(food_df, on='FoodID', how='left')
    )

    nutrients_joined_df_dropped = drop_unnecessary_columns_nutrient(nutrients_joined_df)
    nutrients_wide_df = pivot_nutrients_wide(nutrients_joined_df_dropped)
    
    # === Normalize FoodDescription ===
    nutrients_wide_df['FoodDescription'] = nutrients_wide_df['FoodDescription'].apply(normalize_food_description)
    
    # === Merge Yield Amount ===
    df_with_yield = merge_yield_into_final(nutrients_wide_df, yield_amount_df)

    
    # === Merge Conversion Factor ===
    df_with_conversion = merge_conversion_intermediate(conv_factor_df, measure_df)
    
    df_with_conversion_and_yield = merge_conversion_into_final(df_with_yield, df_with_conversion)
    
    df_final = group_and_filter_by_exact_measure(df_with_conversion_and_yield)

    # Add NormalizedFoodDescription column
    df_final["NormalizedFoodDescription"] = df_final["FoodDescription"].apply(normalize_food_name)

    
    # === Reorder columns ===
    # Assume df is your final dataframe after pivoting wide and merging conversion factor
    priority_cols = ['FoodID', 'FoodDescription','NormalizedFoodDescription','YieldAmount','ConversionFactorValue', 'MeasureDescription']

    # Get all the nutrient columns by excluding the priority ones
    nutrient_cols = [col for col in df_final.columns if col not in priority_cols]

    # Reorder the dataframe

    df_final = df_final[priority_cols + nutrient_cols]
    load_to_csv(df_final, OUTPUT_PATH)


if __name__ == "__main__":
    main()