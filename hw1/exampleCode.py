from matplotlib import pyplot as plt
import numpy as np
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from data import X, y, X_, y_

NB = [GaussianNB, BernoulliNB]
for f in NB:
    model = f()
    model.fit(X, y)
    preds = model.predict(X_)
    ## base line accuracy
    # print(preds[:10])
    # print(y_[:10])
    print((preds == y_)[:10])
    correct_count = np.sum(preds == y_)
    print(correct_count / y_.shape[0])
    
# heights = [i for i in range(10)]
# xticks = [chr(ord('a') + i) for i in heights]
# plt.bar_label(plt.bar(xticks, heights, color='black'))

## numpy
# X = np.linspace(-2*np.pi, 2*np.pi, 100)
# Y = X**2
# Z = np.sin(X)
# plt.title(r'Parabola and Sine Wave Example')
# plt.xlabel('X axis')
# plt.ylabel('Y axis')
# plt.plot(X, Y, 'co-')
# plt.plot(X, Z, 'ko-')
# plt.tight_layout()

## matplotlib
# plt.plot([0, 1, 2, 3, 4, 5], [0, 1, 4, 9, 16, 25], 'kx-')
# plt.plot([0, 1, 4, 9, 16, 25], [0, 1, 2, 3, 4, 5], 'cs')

plt.show()