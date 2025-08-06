import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as lm
mydata= pd.read_csv("trees_oxygen.csv")
x= mydata[["trees_planted"]]
y=mydata[["oxygen_level"]]
pt.scatter(x,y)
pt.show()
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[8]]))