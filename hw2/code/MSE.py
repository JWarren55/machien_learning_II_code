import numpy as np

# i, Enrollment,Hour of the Day, Class Level, Number of Pets
data = np.loadtxt('../media/toy.csv', skiprows=1, delimiter=',', dtype=object)

def mse(predicted, actual):
    return np.mean((predicted - actual) ** 2)

def predict(data):
    return np.mean(data)

enrollment = data[:,1].astype(int)
hour_of_day = data[:,2].astype(int)
class_level = data[:,3].astype(int)

over50 = []
under50 = []
for e in range(len(enrollment)):
    if enrollment[e] >= 50:
        over50.append(e)
    else:
        under50.append(e)
print(mse(predict(over50), over50) + mse(predict(under50), under50))

hour0 = []
hour1 = []
for h in range(len(hour_of_day)):
    if hour_of_day[h] == 0:
        hour0.append(h)
    else:
        hour1.append(h)
print(mse(predict(hour0), hour0) + mse(predict(hour1), hour1))

level0 = []
level1 = []
for l in range(len(class_level)):
    if class_level[l] == 0:
        level0.append(l)
    else:
        level1.append(l)
print(mse(predict(level0), level0) + mse(predict(level1), level1))
