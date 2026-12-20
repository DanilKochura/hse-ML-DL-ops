from io import BytesIO
from unittest.mock import Mock

import pandas as pd
from botocore.exceptions import EndpointConnectionError

from stuff.pipeline import prepare_data
from stuff.s3_functions import read_data

# проверяем скачивание из S3
def test_read_s3():
    s3 = Mock()
    s3.get_object.return_value = {
        "Body": BytesIO(b"listing_id,price\n1,120\n2,80\n") # имитируем структру csv-файла
    }

    df = read_data("test-bucket", "train.csv", s3)

    assert df.shape == (2, 2)
    assert df["price"].tolist() == [120, 80]


# проверяем локальную подгрузку при ошибках сети
def test_read_local_fallback(sample_data, tmp_path):
    s3 = Mock()
    s3.get_object.side_effect = EndpointConnectionError(
        endpoint_url="https://example.com"
    )

    local_path = tmp_path / "train.csv"
    sample_data.to_csv(local_path, index=False)
    df = read_data("test-bucket", "train.csv", s3, local_path)

    pd.testing.assert_frame_equal(df, sample_data)

# проверяем подготовку данных
def test_prepare_data(sample_data):
    X, y = prepare_data(sample_data)

    assert X.shape == (5, 10)
    assert "price" not in X.columns
    assert "listing_id" not in X.columns
    assert "snapshot_date" not in X.columns

    pd.testing.assert_series_equal(y, sample_data["price"])