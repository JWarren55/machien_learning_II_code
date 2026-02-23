import numpy as np
from matplotlib import pyplot as plt
from sklearn.linear_model import Ridge


n = 7
X = 1 / (np.arange(1, n + 1) + np.arange(0, n).reshape(-1, 1))  # n by n
y = np.ones(n)
alphas = np.logspace(-10, -2)

betas = []
for alpha in alphas:
    model = Ridge(fit_intercept=False, alpha=alpha)
    model.fit(X, y)
    betas.append(model.coef_)
    
# print(model.coef_)
# print(model.coef_.shape)

# print(batas)
caption = [f'$\\beta_{i}$' for i in range(X.shape[1])]
plt.plot(alphas, betas, label=caption)
plt.xlabel(f'$\\alpha$')
plt.ylabel(f'$\\beta$')
plt.xscale('log')
plt.tight_layout()
plt.legend()
plt.show()