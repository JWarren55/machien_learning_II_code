import numpy as np
from matplotlib import pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Lasso


# 0       1         2     3    4    5      6
# pclass  survived  name  sex  age  sibsp  parch
# 7       8     9      10        11    12    13
# ticket  fare  cabin  embarked  boat  body  home.dest  


data = np.loadtxt('../media/titanic.csv', delimiter=',', dtype=object)
features = data[0]
data = data[1:]
y = data[:, 1].astype(np.float64)



transformers=[
    ('boat_body', Pipeline([
        ('exists', FunctionTransformer(lambda x: np.int64(x == ''))),
    ]), [11, 12]),
    ('categorical', Pipeline([
        ('to_nan', FunctionTransformer(lambda x: np.where(x == '', np.nan, x))),
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown='ignore'))
    ]), [0, 3, 10]),
    ('numerical', Pipeline([
        ('to_nan', FunctionTransformer(lambda x: np.where(x == '', np.nan, x))),
        ('impute', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), [4, 5, 6, 8])
]

preprocessor = ColumnTransformer(transformers)
X_transformed = preprocessor.fit_transform(data)
features_transformed = [
    'boat', 'body', 'pclass_1', 'pclass_2', 'pclass_3', 'sex_female', 'sex_male',
    'embarked_C', 'embarked_Q', 'embarked_S', 'age', 'sibsp', 'parch', 'fare'
]

##############################################################################################3
alpha = 0.001 
model = Lasso(alpha=alpha, max_iter=10000)
model.fit(X_transformed, y)

beta = model.coef_

plt.figure(figsize=(12, 5))
plt.bar(features_transformed, beta)
plt.xticks(rotation=0)
plt.ylabel("Lasso coefficient (beta_i)")
plt.title(f"Lasso coefficients (alpha={alpha})")
plt.tight_layout()
plt.show()

# Print most important features by magnitude
pairs = list(zip(features_transformed, beta))
pairs_sorted = sorted(pairs, key=lambda t: abs(t[1]), reverse=True)

print()
print("Top features by beta:")
for name, b in pairs_sorted[:8]:
    print(f"{name:12s}  beta={b:.6f}")