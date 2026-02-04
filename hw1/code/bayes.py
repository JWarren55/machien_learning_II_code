import numpy as np
from matplotlib import pyplot as plt
from sklearn.naive_bayes import GaussianNB, MultinomialNB, ComplementNB
from sklearn.naive_bayes import BernoulliNB, CategoricalNB
from data import X, y, X_, y_

class NaiveBayes:
    def __init__(self, X, y):
        ## Data
        self.X = X.copy()
        self.y = y.astype(int)
        
        ## number of features (columns)
        self.n_features = X.shape[1]
        
        ## unique labels for y (2: {0, 1})
        self.classes = np.unique(self.y)
        
    ## final prediction function, the arg max
    def predict(self, x):
        x = np.array(x, copy=True)

        ## start without a prediction
        best_y = None
        ## no score is best yet
        best_score = -np.inf

        ## for each in Y, compute score
        ## here, Y = {0, 1}
        for y in self.classes:
            ## score = ln P(y) + ln P(x_i | y)
            score = self.pr_y_given_x(y, x)
            ## if the score is the new best, update prediction
            if score > best_score:
                best_score = score
                best_y = y

        ## return prediction
        return best_y
        
    ## find score = ln P(y) + ln P(x_i | y)
    def pr_y_given_x(self, y, x):
        ## score = ln P(y) + ln P(x_i | y)
        
        ## score = ln P(y)
        score = np.log(self.pr_y(y))
        
        ## for each column
        for i in range(self.n_features):
            xi = x[i]
            xi = int(xi)
            
            ## P(x_i | y)
            p = self.pr_xi_given_y(xi, i, y)
            
            score += np.log(p)
            
        return float(score)
            
    ## compute P(x_i | y)
    def pr_xi_given_y(self, xi, i, y):
        ## smoothing strength, prevent zero probabilities
        alpha = 1.0
        
        ## count of samples where y_i = y
        X_y = self.X[self.y == y]
        
        ## count of samples where y_i = y and x_i = xi
        count = np.sum(X_y[:, i] == xi)
        
        ## total count of samples where y_i = y
        total_count = X_y.shape[0]
        
        ## number of unique values xi can take
        n_unique_xi = len(np.unique(self.X[:, i]))
        
        ## P(xi | y) with Laplace smoothing
        p = (count + alpha) / (total_count + alpha * n_unique_xi)
        
        return p
        
    ## compute P(y), this is the chance of 0 or 1 with no information
    def pr_y(self, y):
        ## P(y) = count(y) / n_samples
        return np.sum(self.y == y) / self.y.shape[0]

def main():
    result = {}
    ## baseline
    result['baseline'] = np.sum(y_) / y_.shape[0]
    
    ## our implementation
    ourModel = NaiveBayes(X, y)
    pred = np.array([ourModel.predict(x) for x in X_], dtype=int)
    result['our_NB'] = float(np.sum(pred == y_) / y_.shape[0])
    
    ## other models
    NB = [GaussianNB, MultinomialNB, ComplementNB, BernoulliNB]
    for f in NB:
        model = f()
        model.fit(X, y)
        result[f] = float(model.score(X_, y_))
        
    ## CategoricalNB
    catX = X.copy()
    catX_ = X_.copy()
    catX[:, 2:4] = 10 * np.round(catX[:, 2:4] / 10)
    catX_[:, 2:4] = 10 * np.round(catX_[:, 2:4] / 10)

    catModel = CategoricalNB()
    catModel.fit(catX, y)
    result['CategoricalNB'] = float(catModel.score(catX_, y_))
    
    ## sort results by accuracy
    result = dict(sorted(result.items(), key=lambda item: item[1], reverse=True))
    
    ## print results
    names = []
    accuracies = []
    for k, v in result.items():
        try:
            print(f"{k.__name__:14s}: {v:.4f}")
            names.append(k.__name__)
        except:
            print(f"{k:14s}: {v:.4f}")
            names.append(k)
        accuracies.append(v)
            
    ## build bar plot
    plt.figure()
    plt.bar(names, accuracies)
    plt.ylabel("Accuracy")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()

main()