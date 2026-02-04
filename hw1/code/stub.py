import numpy as np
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


model = NaiveBayes(X, y)
if __name__ == '__main__':
    preds = [model.predict(x) for x in X_]
    accuracy = np.sum(preds == y_) / y_.shape[0]
    print(f'Accuracy: {accuracy}')
    
print(model.pr_y(1))
