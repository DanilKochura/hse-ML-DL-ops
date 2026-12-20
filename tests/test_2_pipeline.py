from io import BytesIO
from re import X
from unittest.mock import Mock

import numpy as np
import pandas as pd
from botocore.exceptions import EndpointConnectionError

from stuff.pipeline import prepare_data, NUM_FEATURES
from stuff.s3_functions import read_data


# проверяем заполнение медианоц
def test_imputer(prepared_data, trained_pipeline):
    preprocessor = trained_pipeline.named_steps["preprocessor"]
    imputer = preprocessor.named_transformers_["num"]

    transformed = imputer.transform(prepared_data[0][NUM_FEATURES])

    assert transformed[2, 5] == 2.5 # медиана для [1 3 2 4]
    assert transformed[3, 3] == 1.5 # медиана для [1 2 1 2]


# проверяем что предсказаний столько же сколько иксов
def test_predictions(prepared_data, trained_pipeline):
    predictions = trained_pipeline.predict(prepared_data[0])
    assert predictions.shape[0] == len(prepared_data[0])

# проверяем предсказание неизвестной категории
def test_unknown_category(prepared_data, trained_pipeline):
    X_new = prepared_data[0].iloc[:1].copy()
    X_new["neighbourhood_cleansed"] = "ABCDE"

    predictions = trained_pipeline.predict(X_new)

    assert np.isfinite(predictions).all() # предсказание не упало