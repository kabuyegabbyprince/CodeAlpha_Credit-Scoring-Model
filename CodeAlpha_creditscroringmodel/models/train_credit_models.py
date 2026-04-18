import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

os.makedirs('models', exist_ok=True)

print('Generating synthetic credit dataset...')
np.random.seed(42)

n_samples = 10000
data = pd.DataFrame({
    'age': np.random.normal(45, 12, n_samples).clip(18, 80).astype(int),
    'income': np.random.exponential(50000, n_samples).clip(10000, 200000),
    'debt_ratio': np.random.uniform(0, 1, n_samples),
    'months_loan': np.random.exponential(60, n_samples).clip(1, 360).astype(int),
    'late_payments': np.random.poisson(0.5, n_samples).clip(0, 10),
    'credit_util': np.random.uniform(0, 1, n_samples),
    'num_credit_lines': np.random.poisson(3, n_samples).clip(1, 15),
    'recent_inquiries': np.random.poisson(0.3, n_samples).clip(0, 5)
})

# Target: good credit (1) vs bad (0) - correlated with features
data['good_credit'] = (
    (data['income'] > 40000) & 
    (data['debt_ratio'] < 0.4) & 
    (data['late_payments'] < 2) & 
    (data['credit_util'] < 0.6) & 
    (data['age'] > 25) &
    np.random.uniform(0,1,n_samples) > 0.3
).astype(int)

print(f'Dataset created: {data.shape[0]} samples, {data.shape[1]-1} features')
print(data['good_credit'].value_counts(normalize=True))

X = data.drop('good_credit', axis=1)
y = data['good_credit']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train ensemble
lr = LogisticRegression(random_state=42, max_iter=1000)
dt = DecisionTreeClassifier(random_state=42, max_depth=8)
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=8)

lr.fit(X_train_scaled, y_train)
dt.fit(X_train_scaled, y_train)
rf.fit(X_train_scaled, y_train)

# Evaluate
print('\nModel Performance:')
for name, model in [('Logistic', lr), ('Tree', dt), ('Forest', rf)]:
    y_pred = model.predict(X_test_scaled)
    auc = roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:,1])
    print(f'{name}: AUC {auc:.3f}')

ensemble = {
    'models': {'lr': lr, 'dt': dt, 'rf': rf},
    'scaler': scaler,
    'feature_names': X.columns.tolist()
}

joblib.dump(ensemble, 'models/credit_model.pkl')
print('\nCredit scoring ensemble saved! Ready for FastAPI app.')

