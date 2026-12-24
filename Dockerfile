FROM python:3.12-slim
WORKDIR /app
COPY requirements-forecast.txt .
RUN pip install --no-cache-dir -r requirements-forecast.txt
COPY src src
COPY configs configs
COPY item_115892_train.csv .
RUN python -m src.train
ENTRYPOINT ["python", "-m", "src.batch"]
CMD ["item_115892_train.csv"]
