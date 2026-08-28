import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Load dataset
data = pd.read_csv("../data/raw/titanic.csv")

# Feature engineering
data["FamilySize"] = data["SibSp"] + data["Parch"] + 1

data["IsAlone"] = data["FamilySize"].apply(
    lambda x: "Alone" if x == 1 else "With Family"
)

data["AgeGroup"] = pd.cut(
    data["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teenager", "Young Adult", "Adult", "Senior"]
)

data["SurvivalStatus"] = data["Survived"].map({
    0: "Did Not Survive",
    1: "Survived"
})

data["EmbarkedPort"] = data["Embarked"].map({
    "C": "Cherbourg",
    "Q": "Queenstown",
    "S": "Southampton"
})

print("Dataset loaded and prepared successfully.")