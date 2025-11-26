import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import re

# -------------------------
# 1️⃣ Load Data
# -------------------------
train_df = pd.read_csv("dataset/train.csv")
test_df = pd.read_csv("dataset/test.csv")

TARGET_COL = 'price'
ID_COL = 'sample_id'

# -------------------------
# 2️⃣ Detect main text column
# -------------------------
# Exclude sample_id and target
text_cols = [c for c in train_df.columns if c not in [ID_COL, TARGET_COL]]

# Pick the first text-like column (object type) as main product column
product_col = None
for col in text_cols:
    if train_df[col].dtype == 'object':
        product_col = col
        break

if product_col is None:
    raise ValueError("No text column found for product info!")

print(f"Detected product text column: {product_col}")

# -------------------------
# 3️⃣ Feature Engineering
# -------------------------
keywords = ['kg', 'g', 'ml', 'l', 'pack', 'pcs', 'pro', 'xl', 'mini', 'set', 'bundle']

def add_text_features(df, text_col):
    # Text features from main column
    df['name_len'] = df[text_col].astype(str).apply(len)
    df['name_word_count'] = df[text_col].astype(str).apply(lambda x: len(x.split()))
    for kw in keywords:
        df[f'kw_{kw}'] = df[text_col].astype(str).str.lower().str.contains(kw).astype(int)
    return df

train_df = add_text_features(train_df, text_col=product_col)
test_df = add_text_features(test_df, text_col=product_col)

# -------------------------
# 4️⃣ Numeric & Unit Extraction
# -------------------------
def extract_numeric_unit(df, text_col):
    # Numeric values
    df['num'] = df[text_col].astype(str).apply(
        lambda x: float(re.search(r'\d+\.?\d*', x).group()) if re.search(r'\d+\.?\d*', x) else 0
    )
    # Units
    units = ['kg', 'g', 'ml', 'l', 'pack', 'pcs']
    for u in units:
        df[f'unit_{u}'] = df[text_col].astype(str).str.lower().str.contains(u).astype(int)
    return df

train_df = extract_numeric_unit(train_df, text_col=product_col)
test_df = extract_numeric_unit(test_df, text_col=product_col)

# -------------------------
# 5️⃣ Smoothed Target Encoding
# -------------------------
cat_cols = train_df.select_dtypes(include=['object']).columns.tolist()
cat_cols = [col for col in cat_cols if col != product_col]

def target_encode(trn_series, tst_series, target, min_samples_leaf=1, smoothing=1):
    temp = pd.concat([trn_series, target], axis=1)
    averages = temp.groupby(by=trn_series.name)[target.name].agg(["mean", "count"])
    smoothing_val = 1 / (1 + np.exp(-(averages["count"] - min_samples_leaf) / smoothing))
    prior = target.mean()
    averages[target.name] = prior * (1 - smoothing_val) + averages["mean"] * smoothing_val
    
    trn_encoded = trn_series.map(averages[target.name])
    tst_encoded = tst_series.map(averages[target.name]).fillna(prior)
    return trn_encoded, tst_encoded

for col in cat_cols:
    train_df[col + '_te'], test_df[col + '_te'] = target_encode(
        train_df[col], test_df[col], target=train_df[TARGET_COL], min_samples_leaf=20, smoothing=10
    )

train_df = train_df.drop(columns=cat_cols)
test_df = test_df.drop(columns=cat_cols)

# -------------------------
# -------------------------
# 6️⃣ Prepare Features
# -------------------------

# Drop main text column
train_df = train_df.drop(columns=[product_col])
test_df = test_df.drop(columns=[product_col])

y = train_df[TARGET_COL]
X = train_df.drop(columns=[TARGET_COL, ID_COL])
X_test = test_df.drop(columns=[TARGET_COL, ID_COL], errors='ignore')

# Keep only numeric columns to avoid median() crash
X = X.select_dtypes(include=['number'])
X_test = X_test.select_dtypes(include=['number'])

# Fill missing numeric values
X = X.fillna(X.median())
X_test = X_test.fillna(X.median())

# Align test columns with train columns
X_test = X_test.reindex(columns=X.columns, fill_value=0)


# -------------------------
# 7️⃣ SMAPE Metric
# -------------------------
def smape(y_true, y_pred):
    return 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))

def lgb_smape(y_pred, dataset):
    y_true = dataset.get_label()
    return 'SMAPE', smape(y_true, y_pred), False

# -------------------------
# 8️⃣ Train/Test Split
# -------------------------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_val, label=y_val)

# -------------------------
# 9️⃣ LightGBM Parameters
# -------------------------
params = {
    'objective': 'regression',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 50,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 1.0,
    'reg_lambda': 1.0,
    'metric': 'rmse',
    'verbose': -1,
    'seed': 42
}

# -------------------------
# 🔟 Train Model
# -------------------------
num_boost_round = 500
model = lgb.train(
    params,
    train_data,
    num_boost_round=num_boost_round,
    valid_sets=[val_data],
    feval=lgb_smape
)

# -------------------------
# 1️⃣1️⃣ Validation
# -------------------------
y_val_pred = model.predict(X_val)
val_smape = smape(y_val, y_val_pred)
print(f"Validation SMAPE: {val_smape:.2f}%")

# -------------------------
# 1️⃣2️⃣ Predict Test Set
# -------------------------
test_preds = model.predict(X_test)

submission = pd.DataFrame({
    ID_COL: test_df[ID_COL],
    TARGET_COL: test_preds
})

submission.to_csv('test_out.csv', index=False)
print("✅ test_out.csv generated successfully!")
