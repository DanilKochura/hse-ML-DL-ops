FROM python:3.11-slim
LABEL authors="danilkocura"

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY train.py .
COPY stuff/s3_functions.py ./stuff/s3_functions.py

CMD ["python", "train.py"]