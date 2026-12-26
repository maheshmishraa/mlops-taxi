# Taxi Trip Duration API

Predicts how long a New York City green taxi trip will take, in minutes. The model is simple on purpose: the project is about the MLOps steps around it, from experiment tracking to a tested Docker deployment.

![build](https://github.com/maheshmishraa/mlops-taxi/actions/workflows/ci.yml/badge.svg)

## How it works

```mermaid
flowchart LR
    A[Taxi trip data] --> B[Clean and train in Colab]
    B --> C[Track and register in MLflow]
    C --> D[FastAPI service]
    D --> E[Docker image]
    E --> F[GitHub Actions build and test]
    A --> G[Evidently drift check]
```

## Results

Mean absolute error (MAE) is the average size of the miss, in minutes. Every model was tested on the same 20% of trips, which were held back from training.

| Model | Features | MAE (minutes) |
| --- | --- | --- |
| Linear regression | Distance | 6.97 |
| Random forest | Distance, pickup zone, drop-off zone | 3.50 |
| **Random forest (deployed)** | Distance, pickup zone, drop-off zone, pickup hour | **3.32** |

## Data

- **Source:** [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), green taxis
- **Training month:** November 2024
- **Drift check month:** December 2024
- **Cleaning:** trips shorter than 1 minute or longer than 60 minutes are removed

## Run it

You need Docker.

```
git clone https://github.com/maheshmishraa/mlops-taxi.git
cd mlops-taxi
docker build -t taxi-api .
docker run -p 8000:8000 taxi-api
```

Then open this link for a 3-mile trip at 6 pm:

```
http://127.0.0.1:8000/predict?distance=3&pickup=74&dropoff=75&hour=18
```

Response:

```json
{"minutes": 19.1}
```

| Parameter | Meaning |
| --- | --- |
| `distance` | Trip distance in miles |
| `pickup` | Pickup taxi zone ID |
| `dropoff` | Drop-off taxi zone ID |
| `hour` | Pickup hour, 0 to 23 |

## Automated checks

On every push, GitHub Actions builds the Docker image, starts the container and sends it a test trip. The run fails if the API does not answer.

## Monitoring

Evidently compared the four input features between November and December 2024. None of them drifted, so there was no sign that the model needed retraining.

## Limitations and next steps

- The model was trained on one month, so it has not seen other seasons.
- The drift check is run by hand, and retraining is not automated yet.
- Planned: automatic data checks, data versioning with DVC, scheduled retraining and an Azure deployment.

## Tools

Python, pandas, scikit-learn, MLflow, FastAPI, Docker, Evidently, GitHub Actions
