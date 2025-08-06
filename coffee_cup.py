import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm
mydata= pd.read_csv("coffee_cup.csv")
x= mydata[["coffee_cup"]]
y=mydata[["completed"]]
pt.scatter(x,y)
pt.show()
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[4.5]]))