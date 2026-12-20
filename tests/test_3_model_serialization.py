import pickle
from io import BytesIO
from re import X
from unittest.mock import Mock

import numpy as np
import pandas as pd
from botocore.exceptions import EndpointConnectionError

from stuff.pipeline import prepare_data, NUM_FEATURES
from stuff.s3_functions import read_data


# проверяем предсказания модели после сохранеиня и чтения
def test_pipeline_serialization(prepared_data, trained_pipeline, tmp_path):

    X, y = prepared_data
    predictions = trained_pipeline.predict(X)

    with open(tmp_path / "model.pkl", "wb") as f:
        pickle.dump(trained_pipeline, f)

    with open(tmp_path / "model.pkl", "rb") as f:
        loaded_pipeline = pickle.load(f)

    loaded_preds = loaded_pipeline.predict(X)


    assert loaded_preds.shape == predictions.shape
    np.testing.assert_allclose(loaded_preds, predictions)