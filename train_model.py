import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Load the dataset
df = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')

#Simple preprocessing
df = df[['Survived', 'Sex', 'Fare']].dropna()
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

x = df[['Sex', 'Fare']]
y = df['Survived']

# Train the model and save it
model = LogisticRegression()
model.fit(x,y)
joblib.dump(model, 'olimpic_model.pkl')