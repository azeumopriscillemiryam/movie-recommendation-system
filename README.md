# movie-recommendation-system
AI Internship Week 3 – Personalized Movie Recommendation System using Data Science, Statistical Modeling, Collaborative Filtering, Matrix Factorization and Machine Learning.


# CineMatch AI

## Intelligent Movie Recommendation System

IBM AI Internship - Week 3

Machine Learning, Deep Learning & Predictive Systems

## Project Overview

CineMatch AI is a personalized movie recommendation
system developed using Python, statistical modeling,
collaborative filtering and matrix factorization.

## Dataset

MovieLens Latest Small - GroupLens Research.

- 100,836 ratings
- 9,742 movies
- 610 users
- Rating scale: 0.5 to 5

Source:
https://grouplens.org/datasets/movielens/

## Methodology

1. Data collection
2. Exploratory data analysis
3. Descriptive statistics
4. Data preprocessing
5. User-item matrix construction
6. Model training
7. Performance evaluation
8. Personalized recommendations
9. Interactive application deployment

## Recommendation Algorithms

- Popularity-Based Baseline
- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering
- Truncated SVD Matrix Factorization

## Evaluation Metrics

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Precision@10
- Recall@10
- Hit Rate@10

## Installation

    pip install -r requirements.txt

## How to Run

Download the dataset:

    python download_data.py

Perform statistical analysis:

    python exploratory_analysis.py

Preprocess the dataset:

    python preprocessing.py

Train recommendation models:

    python train_model.py

Evaluate model performance:

    python evaluate.py

Generate terminal recommendations:

    python recommender.py

Launch the web application:

    streamlit run app.py

Run automated tests:

    python -m unittest test_recommender -v

## Results

Evaluation results and statistical charts are
available in the results directory.

## Statistical Analysis

![Rating Distribution](results/rating_distribution.png)

![Popular Movies](results/popular_movies.png)

## Model Evaluation

![Prediction Errors](results/model_error_comparison.png)

![Ranking Metrics](results/ranking_comparison.png)

## Technologies

- Python
- Pandas
- NumPy
- SciPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- GitHub Codespaces

## Limitations

The dataset is highly sparse.

The model uses historical ratings and does not
fully capture changing user preferences.

New users receive popularity-based recommendations.

The evaluation uses a random, user-stratified split
rather than a chronological split.

Truncated SVD uses zero-filled centered ratings
rather than an observed-only factorization loss.

## Conclusion

This project demonstrates statistical analysis,
predictive modeling, collaborative filtering,
dimensionality reduction and recommendation
system evaluation.

## Author

Your Full Name

Data Science & Statistical Modeling
