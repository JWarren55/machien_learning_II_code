import numpy as np
from matplotlib import pyplot as plt
from sklearn import tree
from data import X, X_, y, y_, data

def chanceY_givenX(y, x):
    
    ## number of rows in data where x matches
    n_x = np.sum((data[:, 0] == x[0]) & (data[:, 1] == x[1]) & (data[:, 2] <= x[2]))
    
    if n_x == 0:
        return 0.0
    
    ## if row in data match x given (age is less than or equal) and y = y. +1
    n_y_and_x = np.sum((data[:, 0] == x[0]) & (data[:, 1] == x[1]) & (data[:, 2] <= x[2]) & (data[:, 3] == y))
    
    return n_y_and_x / n_x

dtc = tree.DecisionTreeClassifier(random_state=0)

dtc = dtc.fit(X, y)

plt.figure(figsize=(24,8))

tree.plot_tree(
    dtc,
    feature_names = ["pclass", "sex", "age"],
    class_names = ["died", "survived"],
    fontsize = 10,
    max_depth = 4
)

## Accuracy of model
print("Decision Tree Classifier accuracy: " + str(dtc.score(X_, y_)))

## Example chance calculations
print("chance a 1st class, male infant survives: " + str(chanceY_givenX(1, [1, 1, 1])))

plt.tight_layout()
plt.show()