import math
from sklearn.datasets import load_iris
import numpy as np

def entropy_binary(lst):
    n = len(lst)

    count = lst.count(lst[0])
    p = count / n

    if p == 0 or p == 1:
        return 0

    return -(
        p * math.log2(p) +
        (1 - p) * math.log2(1 - p)
    )
    
iris = load_iris()
X, y = iris.data, iris.target

enin = []

setosa = []
versicolor = []
virginica = []

samples = [10, 25, 50]
iris.target[samples]
iris.target_names[iris.target[samples]]

## categorize based on petal length
for item in range(len(y)):
    if X[item][2] <= 2:
        setosa.append(y[item])
    elif X[item][2] <= 4.8:
        versicolor.append(y[item])
    # elif X[item][2] <= 5.2:
    #     virginica.append(y[item])
    # elif X[item][2] <= 5.3:
    #     versicolor.append(y[item])
    else:
        virginica.append(y[item])

enin.append(entropy_binary(setosa))
enin.append(entropy_binary(versicolor))
enin.append(entropy_binary(virginica))

print(len(setosa), len(versicolor), len(virginica))

print(enin)
