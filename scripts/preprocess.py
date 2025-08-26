"""
Data Preprocessing Script for Vehicle Maintenance Prediction

This script preprocesses vehicle maintenance data for model training.
It handles data cleaning, feature engineering, and creates pipelines.

The script performs the following operations:
1. Loads and cleans the raw data
2. Engineers new features (e.g., km_duration)
3. Reduces cardinality in categorical features
4. Creates and saves a preprocessing pipeline for model training
"""

# Standard library imports
import logging
from pathlib import Path
from tempfile import mkdtemp

# Third-party imports
try:
    import pandas as pd
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import make_column_selector, ColumnTransformer
    from sklearn.pipeline import Pipeline
except ImportError as e:
    raise ImportError(f"Required package not found: {e}")

# Local imports
from scripts.config import DATA_MATRICES_PATH, MODELS_PATH, DATA_PATH

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def load_and_validate_data(data_path: Path) -> pd.DataFrame:
    """Load and validate the raw data from CSV file."""
    logging.info(f"Loading data from {data_path}")
    if not data_path.exists():
        msg = f"Data file not found at {data_path}"
        logging.error(msg)
        raise FileNotFoundError(msg)

    df = pd.read_csv(data_path)
    logging.info(f"Loaded {len(df)} rows of data")

    required_columns = [
        'monthly_tyres', 'monthly_maintenance',
        'distance_km', 'contract_duration'
    ]
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        msg = f"Missing required columns: {missing_cols}"
        logging.error(msg)
        raise ValueError(msg)

    logging.info("Data validation successful")
    return df


def clean_and_engineer_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Clean data and engineer new features."""
    logging.info("Starting data cleaning and feature engineering")
    # Remove irrelevant features and handle missing values

    if target_col == 'monthly_maintenance':
        df_clean = df.drop(columns=['monthly_tyres'])

    if target_col == 'monthly_tyres':
        df_clean = df.drop(columns=['monthly_maintenance'])

    logging.info("Removed irrelevant features")

    # Report missing values
    missing_pct = df_clean.isnull().mean() * 100
    columns_with_missing = missing_pct[missing_pct > 0]
    if not columns_with_missing.empty:
        logging.warning("Missing values detected in columns:")
        for col, pct in columns_with_missing.items():
            logging.warning(f"  - {col}: {pct:.2f}%")

    # Remove rows with missing values
    initial_rows = len(df_clean)
    df_clean.dropna(inplace=True)
    rows_dropped = initial_rows - len(df_clean)
    if rows_dropped > 0:
        dropped_pct = rows_dropped / initial_rows * 100
        msg = f"Dropped {rows_dropped} rows ({dropped_pct:.2f}%) missing"
        logging.info(msg)

    # Check for division by zero
    if (df_clean['contract_duration'] == 0).any():
        msg = "Found contract_duration values of 0"
        logging.error(msg)
        raise ValueError(msg)

    # Calculate kilometers per month
    df_clean.loc[:, 'km_duration'] = (
        df_clean['distance_km'] / df_clean['contract_duration']
    )
    logging.info("Created km_duration feature")

    return df_clean


def reduce_categories(
    df: pd.DataFrame,
    col: str,
    min_perc: float = 0.05
) -> pd.DataFrame:
    """Reduce cardinality of categorical columns by keeping significant cats.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe containing the categorical column
    col : str
        Name of the categorical column to process
    min_perc : float, optional (default=0.05)
        Minimum percentage threshold for keeping a category.
        Categories below this will be grouped into 'Other'

    Returns
    -------
    pandas.DataFrame
        Dataframe with processed categorical column
    """
    # Calculate the percentage of each category
    value_counts = df[col].value_counts()
    total_rows = len(df)
    category_percentages = value_counts / total_rows

    # Keep categories that make up more than min_perc of the data
    significant_cats = category_percentages[
        category_percentages >= min_perc
    ].index

    # Replace less frequent categories with 'Other'
    df[col] = df[col].where(df[col].isin(significant_cats), other='Other')

    # Log the reduction results
    n_grouped = len(value_counts) - len(significant_cats)
    logging.info(
        f"Column {col}: Kept {len(significant_cats)} categories, "
        f"grouped {n_grouped} as 'Other'"
    )

    return df


def prepare_features(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare features for model training."""
    logging.info("Starting feature preparation")
    
    # Split features and target
    y = df[target_col]
    X = df.drop(columns=[target_col])
    logging.info("Split features and target variable")

    # Remove redundant features
    X.drop(columns=['distance_km', 'contract_duration'], inplace=True)
    logging.info("Removed redundant features")

    # Convert vehicle motorization ID to categorical
    id_col = 'vehicle_variant_motorization_id'
    try:
        # Convert float to integer then to string
        X[id_col] = X[id_col].astype(int).astype(str)
        logging.info(f"Converted {id_col} to categorical")
    except ValueError as e:
        msg = f"Failed to convert {id_col} to integer: {e}"
        logging.error(msg)
        raise ValueError(msg)

    # Validate categorical columns
    cat_cols = ['vehicle_variant_segment', id_col, 'brand_name']
    missing_cols = [col for col in cat_cols if col not in X.columns]
    if missing_cols:
        msg = f"Missing categorical columns: {missing_cols}"
        logging.error(msg)
        raise ValueError(msg)

    # Reduce cardinality
    for col in cat_cols:
        X = reduce_categories(X, col, 0.05)
        if 'Other' not in X[col].unique():
            logging.warning(f"No 'Other' category in {col}")

    logging.info("Completed feature preparation")
    return X, y


def create_preprocessing_pipeline(
    X: pd.DataFrame,
    X_train: pd.DataFrame
) -> tuple[ColumnTransformer, pd.DataFrame]:
    """Create and fit preprocessing pipeline."""
    logging.info("Creating preprocessing pipeline")
    
    # Create numerical pipeline
    scaler_pipe = Pipeline([
        ('stdscaler', StandardScaler())
    ]).set_output(transform='pandas')
    logging.info("Created numerical scaling pipeline")

    # Validate numerical columns
    num_selector = make_column_selector(dtype_exclude=object)
    numerical_cols = num_selector(X)
    if not numerical_cols:
        msg = "No numerical columns found for scaling"
        logging.error(msg)
        raise ValueError(msg)
    logging.info(f"Found {len(numerical_cols)} numerical columns")

    # Create categorical pipeline
    ohe_pipe = Pipeline([
        ('ohe', OneHotEncoder(
            sparse_output=False,
            handle_unknown='ignore',
            drop='if_binary'
        ))
    ]).set_output(transform='pandas')
    logging.info("Created categorical encoding pipeline")

    # Validate categorical columns
    cat_selector = make_column_selector(dtype_include=object)
    categorical_cols = cat_selector(X)
    if not categorical_cols:
        msg = "No categorical columns found for encoding"
        logging.error(msg)
        raise ValueError(msg)
    logging.info(f"Found {len(categorical_cols)} categorical columns")

    # Combine pipelines
    preproc = ColumnTransformer([
        ('cat', ohe_pipe, cat_selector),
        ('num', scaler_pipe, num_selector)
    ]).set_output(transform='pandas')
    logging.info("Combined preprocessing pipelines")

    # Fit and transform
    X_train_preproc = preproc.fit_transform(X_train)
    logging.info("Fitted preprocessing pipeline")

    if X_train_preproc.isnull().any().any():
        msg = "Preprocessing resulted in missing values"
        logging.error(msg)
        raise ValueError(msg)

    logging.info("Successfully created preprocessing pipeline")
    return preproc, X_train_preproc


def main():
    """Main function to run the preprocessing pipeline."""
    try:
        logging.info("Starting preprocessing pipeline")
        # Create temporary directory for caching
        _ = mkdtemp()  # Keep for temp file cleanup
        logging.info("Created temporary directory")

        # Load and process data
        target_col = 'monthly_maintenance'

        df_data = load_and_validate_data(DATA_MATRICES_PATH)
        df_clean = clean_and_engineer_features(df_data, target_col=target_col)
        X, y = prepare_features(df_clean, target_col=target_col)

        # Split data
        if len(X) < 100:
            msg = "Dataset too small for meaningful train-test split"
            logging.error(msg)
            raise ValueError(msg)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=0
        )
        logging.info("Split data into train and test sets")

        # Create and fit preprocessing pipeline
        preproc, _ = create_preprocessing_pipeline(X, X_train)

        # Save pipeline
        MODELS_PATH.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            preproc,
            MODELS_PATH / 'preproc_baseline_V2.joblib'
        )
        logging.info("Successfully saved preprocessing pipeline")

        if target_col == 'monthly_maintenance':
            folder_name = 'monthly_maintenance'
        if target_col == 'monthly_tyres':
            folder_name = 'monthly_tyres'

        X_train_preproc = preproc.transform(X_train)
        X_test_preproc = preproc.transform(X_test)

        # Save data
        X_train.to_csv(DATA_PATH / folder_name / 'X_train.csv', index=False)
        X_train_preproc.to_csv(DATA_PATH / folder_name / 'X_train_preproc.csv', index=False)
        X_test.to_csv(DATA_PATH / folder_name / 'X_test.csv', index=False)
        X_test_preproc.to_csv(DATA_PATH / folder_name / 'X_test_preproc.csv', index=False)
        y_train.to_csv(DATA_PATH / folder_name / 'y_train.csv', index=False)
        y_test.to_csv(DATA_PATH / folder_name / 'y_test.csv', index=False)

        logging.info("Successfully saved cleaned data")

    except Exception as e:
        logging.error(f"Preprocessing failed: {e}")
        raise RuntimeError(f"Preprocessing failed: {e}")


if __name__ == "__main__":
    main()
