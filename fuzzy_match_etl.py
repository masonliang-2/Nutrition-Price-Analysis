import pandas as pd
from rapidfuzz import process, fuzz
from typing import List, Optional, Tuple, Callable


# === CONFIG ===
CNF_PATH = "cnf_complete_output.csv"
HAMMER_PATH = "hammer_valid_llm_cleaned.csv"

# === EXTRACT ===
def load_cnf() -> pd.DataFrame:
    return pd.read_csv(CNF_PATH)

def load_hammer() -> pd.DataFrame:
    return pd.read_csv(HAMMER_PATH)

# === TRANSFORM ===
def fuzzy_match(name: str, choices: List[str], scorer = fuzz.token_set_ratio,threshold: int = 85) -> Tuple[Optional[str], Optional[int]]:    
    match = process.extractOne(name, choices, scorer=scorer)
    if match and match[1] >= threshold:
        return match[0], match[1]
    return None, None

def apply_fuzzy_match(
    df_source: pd.DataFrame,
    df_target: pd.DataFrame,
    source_col: str,
    target_col: str,
    scorer: Callable = fuzz.token_set_ratio,
    threshold: int = 85
) -> pd.DataFrame:
    """
    Performs fuzzy matching between two dataframes and returns the merged result.

    Args:
        df_source: DataFrame to match from (e.g., hammer).
        df_target: DataFrame to match to (e.g., CNF).
        source_col: Column in df_source to match.
        target_col: Column in df_target to match.
        scorer: RapidFuzz scorer function (default: token_set_ratio).
        threshold: Minimum match score to accept.

    Returns:
        Merged DataFrame with matches above the threshold.
    """
    # Apply your fuzzy_match function
    matches = df_source[source_col].apply(
        lambda name: fuzzy_match(name, df_target[target_col].tolist(), scorer=scorer, threshold=threshold)
    )

    df_source[["matched_name", "match_score"]] = pd.DataFrame(matches.tolist(), index=df_source.index)

    # Join with df_target
    df_matched = df_source.merge(
        df_target,
        left_on="matched_name",
        right_on=target_col,
        how="inner"
    )

    return df_matched
# === LOAD ===
def load_to_csv(df_summary: pd.DataFrame, output_path: str) -> None:
    df_summary.to_csv(output_path, index=False)

# === MAIN ===
def main():
    # Load data
    df_cnf = load_cnf()
    df_hammer = load_hammer()

    df_matched = apply_fuzzy_match(
        df_source=df_hammer,
        df_target=df_cnf,
        source_col='CleanedNameLLM',
        target_col='NormalizedFoodDescription',
        scorer=fuzz.token_set_ratio,
        threshold=85
    )

    # Output results
    load_to_csv(df_matched, "matched_nutrition_data.csv")
    print("Matching complete. Rows matched:", len(df_matched))
    
if __name__ == "__main__":
    main()