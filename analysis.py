import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer


from sklearn.linear_model import LinearRegression
import statsmodels.api as sm

# === CONFIG ===
INPUT_PATH = "matched_nutrition_data.csv"

NUTRIENT_DV_MAP = {
        "ENERGY (KILOCALORIES) (kCal)": 2000,
        "PROTEIN (g)": 50,
        "FAT (TOTAL LIPIDS) (g)": 75,
        "FATTY ACIDS, SATURATED, TOTAL (g)": 20,
        "CARBOHYDRATE, TOTAL (BY DIFFERENCE) (g)": 275,
        "FIBRE, TOTAL DIETARY (g)": 28,
        "SUGARS, TOTAL (g)": 100, 
        "CHOLESTEROL (mg)": 300,
        "SODIUM (mg)": 2300,
        "CALCIUM (mg)": 1300,
        "IRON (mg)": 18,
        "POTASSIUM (mg)": 3400,
        "VITAMIN C (mg)": 90,
        "VITAMIN D (D2 + D3) (µg)": 20,
        "VITAMIN B-12 (µg)": 2.4,
        "VITAMIN B-6 (mg)": 1.7,
        "RETINOL ACTIVITY EQUIVALENTS (µg)": 900,  # Vitamin A
        "TOTAL FOLACIN (µg)": 400,  # Folate (B9)
        "MAGNESIUM (mg)": 420,
        "ZINC (mg)": 11,
    }

# === EXTRACT ===
def load_data() -> pd.DataFrame:
    return pd.read_csv(INPUT_PATH)

# === TRANSFORM ===
def drop_unnecessary_columns(df: pd.DataFrame) -> pd.DataFrame:
    columns_to_keep = [
        "concatted","CleanedNameLLM","FoodDescription", "PricePer100g","YieldAmount",  # context columns
    ]
    columns_to_keep.extend(NUTRIENT_DV_MAP.keys())  # nutrient columns
    df = df[columns_to_keep].copy()
    return df

def add_percent_dv_columns(df: pd.DataFrame) -> pd.DataFrame:

    for nutrient, dv in NUTRIENT_DV_MAP.items():
        if nutrient in df.columns:
            percent_col = f"{nutrient} %DV"
            df[percent_col] = (df[nutrient] / dv) * 100

    return df

def add_price_per_unit_columns(df: pd.DataFrame) -> pd.DataFrame:
    
    for col in NUTRIENT_DV_MAP.keys():
        nutrient_name = col
        new_col = f"PriceFor100Units_{nutrient_name}"
        df[new_col] = df["PricePer100g"] * 100 / df[col].replace(0, pd.NA)  # avoid divide-by-zero

    return df

def add_price_per_dv_columns(df: pd.DataFrame) -> pd.DataFrame:
    
    for col in df.columns:
        if col.endswith(" %DV"):
            nutrient_name = col.replace(" %DV", "")
            new_col = f"PriceFor100DV_{nutrient_name}"
            df[new_col] = df["PricePer100g"] * 100 / df[col].replace(0, pd.NA)  # avoid divide-by-zero
            
    return df

def convert_pricefor100dv_to_float(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if col.startswith("PriceFor100DV_"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def calculate_cost_per_100dv(df: pd.DataFrame, price_col: str = "PricePer100g", cap_multiplier: int = 10) -> pd.DataFrame:
    nutrient_cols = [
        col for col in df.columns 
        if col not in ["CleanedName", "YieldAmount", "match_score", price_col] 
        and df[col].dtype in [float, int]
    ]
    
    cost_data = []

    for col in nutrient_cols:
        if col.startswith("PriceFor100DV_") and df[col].dtype in [float, int]:
            nutrient_name = col.replace("PriceFor100DV_", "")
            
            dv_col = f"{nutrient_name} %DV"
            if dv_col not in df.columns:
                continue

            # Define cap
            cap = 100 * cap_multiplier  # because %DV is already multiplied by 100

            # Filter: valid, above threshold, and under cap
            df_valid = df[(df[col] > 0) & (~df[col].isna()) & (df[dv_col] >= 5)]
            if not df_valid.empty:
                mean_cost = round(df_valid[col].mean(),2)
                median_cost = round(df_valid[col].median(),2)
                cost = round((df_valid[price_col] * 100 / df_valid[col]).mean(),2)
                cost_data.append((nutrient_name, mean_cost, median_cost,cost,len(df_valid)))
    cost_df = pd.DataFrame(cost_data, columns=["Nutrient", "AvgCostPer100DV", "MedianCostPer100DV","AvgCostPer100Unit","SampleSize"])
    return cost_df.sort_values("AvgCostPer100DV", ascending=False)

def drop_outliers_for_column(df: pd.DataFrame, col: str = "PricePer100g", multiplier: float = 10) -> pd.DataFrame:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - multiplier * IQR
    upper = Q3 + multiplier * IQR
    return df[(df[col] >= lower) & (df[col] <= upper)]

def drop_extreme_dv_rows(df: pd.DataFrame, cap: int = 1000) -> pd.DataFrame:
    dv_cols = [f"{nutrient} %DV" for nutrient in NUTRIENT_DV_MAP.keys()]
    mask = ((df[dv_cols] <= cap) | df[dv_cols].isna()).all(axis=1)

    df_filtered = df[mask].copy()
    """
    def find_excessive_dv(row):
        return [col for col in dv_cols if row[col] > 1000]

    removed = df[~mask]
    removed["Excessive_Nutrients"] = removed.apply(find_excessive_dv, axis=1)
    print(removed[["FoodDescription", "Excessive_Nutrients"]])
    """
    
    return df_filtered


# === LOAD ===
def load_to_csv(df_summary: pd.DataFrame, output_path: str) -> None:
    df_summary.to_csv(output_path, index=False)

# === ANALYSIS ===
def perform_linear_regression(df: pd.DataFrame, target_col: str = "PricePer100g", threshold: int = 5, cap_multiplier: int = 10) -> sm.regression.linear_model.RegressionResultsWrapper:
    valid_cols = [f"{nutrient} %DV" for nutrient in NUTRIENT_DV_MAP.keys()]

    # Keep rows where at least one nutrient is between threshold and cap
    dv_valid = df[valid_cols] >= threshold
    row_filter = dv_valid.any(axis=1)
    df = df[row_filter].copy()
    
    x = df[valid_cols]
    y = df[target_col]
    
    # Normalize all nutrient columns
    scaler = StandardScaler()
    
    imputer = SimpleImputer(strategy="constant", fill_value=0) 
    x_imputed = imputer.fit_transform(x)
    x_scaled = scaler.fit_transform(x_imputed)
    x_scaled = pd.DataFrame(x_scaled, columns=x.columns, index=x.index)
    x_scaled = sm.add_constant(x_scaled)    # Add intercept

    model = sm.OLS(y, x_scaled).fit()
    return model

def perform_ridge_regression(df: pd.DataFrame, target_col: str = "PricePer100g", alpha: float = 1.0) -> pd.Series:
    valid_cols = [f"{nutrient} %DV" for nutrient in NUTRIENT_DV_MAP.keys()]
    
    df = df.dropna(subset=valid_cols + [target_col])
    X = df[valid_cols]
    y = df[target_col]

    # Standardize + Ridge
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(X, y)

    # Get feature names and coefficients
    coefs = model.named_steps['ridge'].coef_
    return pd.Series(coefs, index=valid_cols)

def summarize_ridge_model(coefs: pd.Series) -> None:
    
    sorted_coefs = coefs.sort_values()
    colors = ["red" if val < 0 else "blue" for val in sorted_coefs]

    plt.figure(figsize=(8, 6))
    plt.barh(sorted_coefs.index, sorted_coefs.values, color=colors)
    plt.title("Ridge Coefficients (Standardized Nutrient %DV)")
    plt.xlabel("Coefficient Value")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    plt.show()

def summarize_linear_model(model: sm.regression.linear_model.RegressionResultsWrapper) -> pd.DataFrame:
    summary_df = pd.DataFrame({
        "coef": model.params,
        "pval": model.pvalues,
        "t": model.tvalues,
        "std_err": model.bse,
        "CI_lower": model.conf_int()[0],
        "CI_upper": model.conf_int()[1]
    })
    significant = summary_df[summary_df["pval"] < 0.05]
    print(significant.sort_values("pval"))
    print(model.summary())
    
    coefs = significant.drop("const", errors="ignore").sort_values("coef")
    values = coefs["coef"]
    labels = coefs.index

    colors = ["red" if val < 0 else "blue" for val in values]
    plt.figure(figsize=(8, 6))  # adjust size to give room for labels
    plt.barh(labels, values, color=colors)

    plt.title("Standardized Coefficients (Impact on PricePer100g)")
    plt.xlabel("Coefficient Value")
    plt.axvline(0, color='black', linewidth=0.8)  # line at x=0 for context
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.subplots_adjust(left=0.3)  # Increase as needed (default is ~0.125)

    plt.tight_layout()
    plt.show()
    return summary_df

# === MAIN ===
def main():
    # Load data
    df = load_data()
    
    # Transform data
    df = drop_unnecessary_columns(df)
    df = add_percent_dv_columns(df)
    df = add_price_per_unit_columns(df)
    df = add_price_per_dv_columns(df)
    df = convert_pricefor100dv_to_float(df)
    print(len(df), "rows before dropping outliers")
    df = drop_outliers_for_column(df, col = "PricePer100g", multiplier=10)
    print(len(df), "rows after dropping outliers")
    df = drop_extreme_dv_rows(df, cap=1000)
    print(len(df), "rows after dropping extreme DV rows")

    # Load data
    load_to_csv(df,"analysis_nutrition_data_cleaned.csv")

    # Analysis
        # Linear regression to predict price ~ nutrients
    
    linear_regress_model = perform_linear_regression(df)
    summarize_linear_model(linear_regress_model)

    #ridge_coefs = perform_ridge_regression(df)
    #summarize_ridge_model(ridge_coefs)

    df_analysis = calculate_cost_per_100dv(df)
    load_to_csv(df_analysis,"analysis_avg_nutrient_costs.csv")
    
if __name__ == "__main__":
    main()