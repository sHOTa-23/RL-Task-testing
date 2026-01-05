import numpy as np
import pandas as pd
import joblib

# ============================================================================
# CONFIGURATION
# ============================================================================
TRAIN_PATH = 'train.csv'
TRAIN_Y_PATH = 'train_y.csv'
TEST_PATH = 'test.csv'
SCALER_PATH = 'robust_scaler.bin'  # RobustScaler
SVM_SCALER_PATH = 'svm_scaler.bin'  # StandardScaler for SVM
MODEL_PATH = 'svm_model.bin'

# Define column types
NUMERICAL_COLS = ['age', 'fnlwgt', 'education_num', 'capital_gain', 
                  'capital_loss', 'hours_per_week']
CATEGORICAL_COLS = ['workclass', 'education', 'marital_status', 'occupation', 
                    'relationship', 'race', 'sex', 'native_country']

# ============================================================================
# WoE CALCULATION (SAME AS TRAINING)
# ============================================================================
def calculate_woe(train_series, target, epsilon=0.0001):
    """Calculate WoE mapping from training data"""
    temp_df = pd.DataFrame({'feature': train_series.values, 'target': target.values})
    grouped = temp_df.groupby('feature')['target'].agg(['sum', 'count'])
    grouped.columns = ['events', 'total']
    grouped['non_events'] = grouped['total'] - grouped['events']
    
    total_events = grouped['events'].sum()
    total_non_events = grouped['non_events'].sum()
    
    grouped['dist_events'] = (grouped['events'] / total_events).clip(lower=epsilon)
    grouped['dist_non_events'] = (grouped['non_events'] / total_non_events).clip(lower=epsilon)
    grouped['woe'] = np.log(grouped['dist_events'] / grouped['dist_non_events'])
    
    return grouped['woe'].to_dict()

# ============================================================================
# PREPROCESSING FUNCTION
# ============================================================================
def preprocess(df, woe_mappings=None, is_train=True, y_train=None):
    """
    Preprocess data for Approach 4
    
    Args:
        df: Input dataframe
        woe_mappings: Dictionary of WoE mappings (None for training)
        is_train: Whether this is training data
        y_train: Target variable (only needed if is_train=True)
    
    Returns:
        Processed features, woe_mappings (if training)
    """
    X = df.copy()
    
    # 1. WoE ENCODING
    if is_train:
        woe_mappings = {}
        for col in CATEGORICAL_COLS:
            woe_mappings[col] = calculate_woe(X[col], y_train)
            X[col + '_woe'] = X[col].map(woe_mappings[col]).fillna(0)
        print(f"✓ Calculated WoE for {len(CATEGORICAL_COLS)} categorical features")
    else:
        for col in CATEGORICAL_COLS:
            X[col + '_woe'] = X[col].map(woe_mappings[col]).fillna(0)
        print(f"✓ Applied WoE encoding")
    
    # 2. LOG TRANSFORMS (for skewed features)
    skewed_features = []
    for col in NUMERICAL_COLS:
        skewness = X[col].skew()
        if abs(skewness) > 1:
            skewed_features.append(col)
            X[col + '_log'] = np.log1p(X[col].clip(lower=0))
    
    if is_train:
        print(f"✓ Log transformed {len(skewed_features)} skewed features: {skewed_features}")
    
    # 3. RATIO FEATURES
    X['age_education_ratio'] = X['age'] / (X['education_num'] + 1)
    X['work_intensity'] = X['hours_per_week'] / X['age']
    X['capital_efficiency'] = (X['capital_gain'] - X['capital_loss']) / (X['hours_per_week'] * 52 + 1)
    
    # 4. HANDLE INF VALUES
    X = X.replace([np.inf, -np.inf], 0)
    
    # 5. SELECT FINAL FEATURES
    woe_cols = [col + '_woe' for col in CATEGORICAL_COLS]
    log_cols = [col + '_log' for col in skewed_features]
    ratio_cols = ['age_education_ratio', 'work_intensity', 'capital_efficiency']
    feature_cols = NUMERICAL_COLS + woe_cols + log_cols + ratio_cols
    
    X_final = X[feature_cols].copy()
    
    if is_train:
        print(f"✓ Created {len(feature_cols)} total features")
        return X_final, woe_mappings, skewed_features
    else:
        print(f"✓ Selected {len(feature_cols)} features")
        return X_final

# ============================================================================
# MAIN INFERENCE PIPELINE
# ============================================================================
def main():
    print("="*80)
    print("APPROACH 4: WoE ENCODING - INFERENCE PIPELINE")
    print("="*80)
    
    # Load data
    print("\n[1] Loading data...")
    train_df = pd.read_csv(TRAIN_PATH)
    y_train = pd.read_csv(TRAIN_Y_PATH).squeeze()  # Convert to Series
    test_df = pd.read_csv(TEST_PATH)
    
    # Handle if y is income labels instead of binary
    if y_train.dtype == 'object':
        y_train = (y_train == '>50K').astype(int)
    
    X_train = train_df
    X_test = test_df
    
    print(f"   Train: {X_train.shape[0]} samples")
    print(f"   Test:  {X_test.shape[0]} samples")
    
    # Preprocess training data (to get WoE mappings)
    print("\n[2] Preprocessing training data...")
    X_train_processed, woe_mappings, skewed_features = preprocess(
        X_train, is_train=True, y_train=y_train
    )
    
    # Preprocess test data (using training WoE mappings)
    print("\n[3] Preprocessing test data...")
    X_test_processed = preprocess(
        X_test, woe_mappings=woe_mappings, is_train=False
    )
    
    # Load scalers (or create new ones if saved files are arrays)
    print("\n[4] Loading/creating scalers...")
    try:
        scaler = joblib.load(SCALER_PATH)
        svm_scaler = joblib.load(SVM_SCALER_PATH)
        
        # Check if they're actually scalers
        if not hasattr(scaler, 'transform'):
            print("   ⚠ Scaler files contain arrays, not scalers. Creating new scalers...")
            from sklearn.preprocessing import RobustScaler, StandardScaler
            scaler = RobustScaler()
            svm_scaler = StandardScaler()
            scaler.fit(X_train_processed)
            print("   ✓ Created and fitted new RobustScaler")
        else:
            print("   ✓ Loaded RobustScaler and StandardScaler")
    except:
        print("   ⚠ Could not load scalers. Creating new ones...")
        from sklearn.preprocessing import RobustScaler, StandardScaler
        scaler = RobustScaler()
        svm_scaler = StandardScaler()
        scaler.fit(X_train_processed)
        print("   ✓ Created and fitted new RobustScaler")
    
    # Scale features
    print("\n[5] Scaling features...")
    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train_processed),
        columns=X_train_processed.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_processed),
        columns=X_test_processed.columns
    )
    
    # Final SVM scaling
    X_train_scaled_fit = svm_scaler.fit_transform(X_train_scaled)
    X_test_final = svm_scaler.transform(X_test_scaled)
    X_train_final = X_train_scaled_fit
    print("   ✓ Applied RobustScaler + StandardScaler")
    
    # Load model and predict
    print("\n[6] Loading model and making predictions...")
    model = joblib.load(MODEL_PATH)
    
    y_proba_test = model.predict_proba(X_test_final)[:, 1]
    print("   ✓ Predictions complete")
    
    # Save predictions
    print("\n[7] Saving predictions...")
    results_df = pd.DataFrame({
        'probability': y_proba_test
    })
    results_df.to_csv('inference.csv', index=False)
    print("   ✓ Saved to 'inference.csv'")
    print(f"   ✓ Saved {len(results_df)} predictions")
    
    # Save WoE mappings for future use
    joblib.dump({'woe_mappings': woe_mappings, 'skewed_features': skewed_features}, 
                'woe_mappings.pkl')
    print("   ✓ Saved WoE mappings to 'woe_mappings.pkl'")
    
    print("\n" + "="*80)
    print("DONE!")
    print("="*80)

if __name__ == "__main__":
    main()