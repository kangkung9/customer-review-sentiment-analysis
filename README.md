# Customer Review Sentiment Analysis

## Overview
This project develops a machine learning model to classify movie reviews as positive or negative using Natural Language Processing (NLP). The goal is to understand sentiment patterns in text and build a model capable of predicting sentiment from new reviews.

## Objectives
- Explore and analyze textual review data.
- Process text data using TF-IDF.
- Train a sentiment classification model.
- Evaluate model performance using accuracy, precision, recall, and F1-score.
- Test the model on unseen reviews.

## Dataset
- **Dataset:** Rotten Tomatoes Movie Reviews
- **Source:** Hugging Face
- **Link:** https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes
- **Total samples:** 10,662 reviews across train, validation, and test splits.
- **Classes:** Positive and Negative

| Split | Samples |
|---|---:|
| Train | 8,530 |
| Validation | 1,066 |
| Test | 1,066 |

The dataset contains movie reviews labeled as positive or negative.

## Tools & Technologies
- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TF-IDF
- Logistic Regression
- Joblib

## Project Workflow
1. Data loading
2. Data inspection and quality checking
3. Exploratory Data Analysis (EDA)
4. Text feature extraction using TF-IDF
5. Baseline model development
6. Hyperparameter tuning
7. Final model training
8. Model evaluation
9. Sentiment prediction on new reviews
10. Model serialization

## Exploratory Data Analysis
EDA was conducted to understand the dataset characteristics, including:
- Sentiment class distribution
- Review length distribution
- Word count analysis
- Comparison of review lengths across sentiment classes

## Model Development
**Feature Extraction:** TF-IDF Vectorizer

Configuration:
- Max features: 30,000
- N-gram range: (1, 2)
- Minimum document frequency: 2

**Model:** Logistic Regression

Hyperparameter tuning was performed using different values of `C`. The best validation performance was obtained with `C = 2`.

## Model Performance

Final evaluation on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 78.52% |
| F1-Score | 78.25% |
| Negative Precision | 78% |
| Negative Recall | 80% |
| Positive Precision | 79% |
| Positive Recall | 77% |

The model achieved approximately 78.5% accuracy on unseen test data.

## Sample Predictions

| Review | Prediction | Confidence |
|---|---|---:|
| This movie is absolutely wonderful and amazing! | Positive | 75.84% |
| The movie was boring and disappointing. | Negative | 94.56% |
| The acting was great but the story was terrible. | Negative | 78.82% |

## Project Structure

```text
customer-review-sentiment-analysis/
├── README.md
├── notebooks/
│   └── customer-review-sentiment-analysis.ipynb
├── artifacts/
│   ├── sentiment_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── confusion_matrix.png
└── images/
    ├── sentiment_distribution.png
    └── review_length_distribution.png
```

## Limitations
- The model may not fully understand context, sarcasm, or complex expressions.
- TF-IDF relies on word patterns rather than deep contextual understanding.
- Reviews containing mixed sentiments may be challenging to classify accurately.

## Conclusion
This project demonstrates a complete machine learning workflow for text classification, from exploratory data analysis and feature engineering to model training, evaluation, and prediction.

The final Logistic Regression model achieved 78.52% test accuracy, providing a baseline for movie review sentiment classification.

## Author
Informatics Graduate | Aspiring Data Analyst & Machine Learning Enthusiast
