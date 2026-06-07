import pandas as pd 
import matplotlib.pyplot as mp 

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


data = pd.read_csv("Student_Performance.csv")

print(data.head(10))
print(data.isnull().sum())

x = data[["Hours Studied"]] # double brackets = the double brackets around "Hours Studied" because scikit-learn expects features in a 2D format.

y = data["Performance Index"]

mp.scatter(x,y)
mp.show()

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state = 42
)

model = LinearRegression()

model.fit(x_train, y_train)

predictions = model.predict(x_test)

print(pd.DataFrame ({
    "Actual" : y_test,
    "Predicted" : predictions
}))

mp.scatter(x,y)
mp.plot(x, model.predict(x), color = "red")
mp.show()

hours = [[6.5]]
score = model.predict(hours)

print("Predicted Score: ", score[0])
print("R2 Score: ",r2_score(y_test, predictions))


