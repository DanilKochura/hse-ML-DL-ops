import pandas as pd
import pytest

from stuff.pipeline import prepare_data, build_pipeline


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5],
        "snapshot_date": ["2026-03-21", "2026-03-21", "2026-03-21", "2026-03-21", "2026-03-21"],
        "latitude": [51.50, 51.51, 51.52, 51.53, 51.54],
        "longitude": [-0.1, -0.2, -0.3, -0.1, -0.2],
        "accommodates": [2, 4, 1, 3, 5],
        "bathrooms": [1.0, 2.0, 1.0, None, 2.0],
        "bedrooms": [1, 2, 1, 2, 3],
        "beds": [1, 3, None, 2, 4],
        "minimum_nights": [1, 2, 3, 1, 2],
        "neighbourhood_cleansed": ["Camden", "Havering", "Camden", "Hackney", "Hackney"],
        "property_type": ["Entire home", "Entire condo", "Private room in home", "Entire home", "Entire condo"],
        "room_type": ["Entire home/apt", "Entire home/apt", "Private room", "Entire home/apt", "Entire home/apt"],
        "price": [120, 250, 80, 180, 300],
    })


@pytest.fixture
def prepared_data(sample_data):
    return prepare_data(sample_data)


@pytest.fixture
def trained_pipeline(prepared_data):
    X, y = prepared_data

    pipeline = build_pipeline(
        n_estimators=5,
        min_samples_leaf=1,
    )
    pipeline.fit(X, y)

    return pipeline