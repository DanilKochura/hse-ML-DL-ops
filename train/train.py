import boto3
import pandas as pd
from pathlib import Path
import os
import pickle
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from stuff.s3_functions import read_data

ACCESS_KEY = os.environ.get("ACCESS_KEY")
KEY_ID = os.environ.get("KEY_ID")


S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/train.csv"
LOCAL_PATH = Path("../data/train.csv")
LOCAL_PATH.parent.mkdir(parents=True, exist_ok=True)

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=KEY_ID,
    aws_secret_access_key=ACCESS_KEY,
    region_name="ru-central1",
)

df = read_data(S3_BUCKET, S3_KEY, s3, LOCAL_PATH)

X = df.drop(columns=["price", "listing_id", "snapshot_date"])
y = df["price"]

cat_features = ["neighbourhood_cleansed", "property_type", "room_type"]
num_features = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]


preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
])


pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1,
    )),
])


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
print(f"MAE на тесте: {mean_absolute_error(y_test, y_pred):.2f}")

model_path = Path("../artifacts/model.pkl")
model_path.parent.mkdir(parents=True, exist_ok=True)
with model_path.open("wb") as file:
    pickle.dump(pipeline, file)

print(f"Модель сохранена: {model_path}")