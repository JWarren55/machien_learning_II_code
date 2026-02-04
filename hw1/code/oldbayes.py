import numpy as np
from matplotlib import pyplot as plt
from sklearn.naive_bayes import GaussianNB, MultinomialNB, ComplementNB
from sklearn.naive_bayes import BernoulliNB, CategoricalNB
from data import X, y, X_, y_

class NaiveBayes:
    def __init__(self, X, y):
        ## x would be a array, row = person and each Colum a category
        self.X = X.copy()
        self.y = y.astype(int)
        
        ## Ex. X.shape = (800, 4)
        ## 800 = num of people
        ## 4 = number of categories
        ## gets number of samples by getting the number of rows
        # self.n_samples = X.shape[0]
        ## how many features we have
        self.n_features = X.shape[1]
        
        ## unique lables for y
        self.classes = np.unique(self.y)
        
        ## self.n_features = self.X.shape[1]
    def predict(self, x):
        ## Make a copy so we don't modify the original row from X_
        x = np.array(x, copy=True)

        ## track score
        best_y = None
        best_score = -np.inf

        ## for each, find argmax
        for y in self.classes:
            score = self.pr_y_given_x(y, x)
            if score > best_score:
                best_score = score
                best_y = y

        ## return argmax
        return best_y
    def pr_y_given_x(self, y, x):
        
        ## log( P(y) )
        score = np.log(self.pr_y(y))
        
        ## for each xi, compute log( P(xi | y) ) and add to score
        for i in range(self.n_features):
            xi = x[i]
            xi = int(xi)
            
            p = self.pr_xi_given_y(xi, i, y)
            
            score += np.log(p)
            
        ## returns argmax [ log P(y) + sum log P(xi | y) ]
        return float(score)
            
    def pr_xi_given_y(self, xi, i, y):
        
        ## smoothing strength, prevent zero probabilities
        alpha = 1.0
        
        ## get all data with matching y
        Xy = self.X[self.y == y]
        col = Xy[:, i].astype(int)

        ## number in y  (col.shape[0])
        Ny = Xy.shape[0]
        
        # number of possible values for feature i
        ## V = number of possible values for feature i
        V = int(np.max(self.X[:, i]) + 1)
        
        ## out of range features
        xi = int(xi)
        if xi < 0 or xi >= V:
            return float(alpha / (Ny + alpha * V))
        
        counts = np.bincount(col, minlength=V).astype(float)
        
        return float((counts[xi] + alpha) / (Ny + alpha * V))
        
    def pr_y(self, y):
        # P(y) = count(y) / N
        ## self.y is a list of 0 and 1 and is counting all matching elements
        ## mean then divides this number by the total number in y
        return np.mean(self.y == y)



def baseline_accuracy(y_true):
    """Majority-class baseline on the given labels (here: y_)."""
    y_true = np.asarray(y_true).astype(int)
    counts = np.bincount(y_true)
    return float(np.max(counts) / np.sum(counts))

def accuracy_from_single_predictor(model, X_test, y_test):
    """For your NaiveBayes which predicts one sample at a time."""
    preds = np.array([model.predict(x) for x in X_test], dtype=int)
    y_test = np.asarray(y_test).astype(int)
    return float(np.mean(preds == y_test))

def main():
    results = {}

    # 1) Baseline (for THIS train/test split produced by data.py)
    results["Baseline"] = baseline_accuracy(y_)

    # 2) Your NaiveBayes (constructor takes X,y and predicts per-row)
    my_model = NaiveBayes(X, y)
    results["My NaiveBayes"] = accuracy_from_single_predictor(my_model, X_, y_)

    # 3) sklearn models (fit on X,y then score on X_,y_)
    sklearn_models = {
        "GaussianNB": GaussianNB(),
        "MultinomialNB": MultinomialNB(),
        "ComplementNB": ComplementNB(),
        "BernoulliNB": BernoulliNB(),
    }

    for name, m in sklearn_models.items():
        m.fit(X, y)
        results[name] = float(m.score(X_, y_))

    # 4) CategoricalNB special handling:
    #    Round age/fare columns (2 and 3) to nearest multiple of 10
    #    Use COPIES so no other model is affected.
    X_cat = X.copy()
    X_cat_test = X_.copy()
    X_cat[:, 2:4] = 10 * np.round(X_cat[:, 2:4] / 10)
    X_cat_test[:, 2:4] = 10 * np.round(X_cat_test[:, 2:4] / 10)

    cat = CategoricalNB()
    cat.fit(X_cat, y)
    results["CategoricalNB"] = float(cat.score(X_cat_test, y_))

    # Print results (so you can answer Q1)
    for k, v in results.items():
        print(f"{k:14s}: {v:.4f}")

    # Q2) Bar plot sorted non-increasing by accuracy
    items = sorted(results.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items]
    accs = [v for _, v in items]

    plt.figure()
    plt.bar(names, accs)
    plt.ylabel("Accuracy")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()