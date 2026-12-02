import boto3
from botocore.exceptions import BotoCoreError, ClientError
from pathlib import Path
import pandas as pd


def read_s3_csv(bucket, key, s3):
    """Прочитайте CSV из S3 и верните DataFrame.

    1. Получите объект: s3.get_object(Bucket=bucket, Key=key).
    2. Прочитайте CSV через pd.read_csv(body).
    """
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def read_data(bucket, key, s3, local_path=None):
    """Попробуйте S3, при сбое доступа или сети прочитайте локальную копию.

    1. В try вызовите read_s3_csv(bucket, key) и верните результат.
    2. Перехватите BotoCoreError, ClientError и OSError.
    3. Если local_path не передан, повторно поднимите исходную ошибку: raise.
    4. Иначе выведите тип ошибки и сообщение о переходе к локальному файлу.
    5. Прочитайте local_path через pd.read_csv.
       Верните DataFrame.

    Не используйте except Exception. Ошибки разбора CSV должны быть видны.
    Если локального файла нет, должен возникнуть FileNotFoundError.
    """
    try:
        data =  read_s3_csv(bucket, key, s3)
    except (BotoCoreError, ClientError, OSError) as e:
        print(e)
        if local_path is None:
            raise e
        data = pd.read_csv(local_path)

    # Напишите реализацию вместо следующей строки.
    return data