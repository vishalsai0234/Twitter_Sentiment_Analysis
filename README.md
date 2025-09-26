# Twitter Sentiment Analysis Project

## Project Overview
This project implements a machine learning pipeline to perform sentiment analysis on Twitter data using natural language processing (NLP) techniques. It leverages text preprocessing, TF-IDF vectorization, and a neural network classifier to categorize tweets into sentiments such as Positive, Negative, Neutral, and Irrelevant. The trained model is deployed via a Streamlit web application for real-time sentiment prediction.

## File Structure
- `Twitter_Sentiment_Analysis_predicted_with_NLP.ipynb`: Jupyter notebook for data preprocessing, model training, evaluation, and exporting artifacts.
- `app.py`: Streamlit application script that loads the trained model and related objects for inference and user interaction.
- `tfidf_vectorizer.pkl`: Serialized TF-IDF vectorizer.
- `labelencoder.pkl`: Serialized Label Encoder for sentiment classes.
- `sentiment_model_inference.h5`: Saved Keras neural network model for sentiment prediction.
- `requirements.txt`: Python packages dependencies for environment setup.
- `twitter.csv`: Raw Twitter data.

## Installation and Setup

### Using Python Virtual Environment
Create and activate virtual environment
```
python -m venv twitter_env
source twitter_env/bin/activate # On Windows use: twitter_env\Scripts\activate
```

Upgrade pip and install dependencies
```
pip install --upgrade pip
pip install -r requirements.txt
```

Download spaCy English model
```
python -m spacy download en_core_web_sm
```

## Running the Application
```
streamlit run app.py
```

After running, open the URL provided (usually http://localhost:8501) in your web browser.

## Project Impact
- Enables real-time sentiment analysis of Twitter data for social media monitoring, brand reputation, and market insights.
- Demonstrates integrating NLP and deep learning for text classification.
- Provides an accessible web interface via Streamlit for non-technical users.

## Future Scope
- Extend support to multiple languages and dialects.
- Integrate transformer-based NLP models such as BERT.
- Enhance preprocessing with advanced tokenization and contextual understanding.
- Incorporate live Twitter API streaming for on-the-fly analysis.
- Develop dashboards for visualization of sentiment trends and topic detection.

## References
- [spaCy Official Documentation](https://spacy.io/usage/linguistic-features)
- [TensorFlow Keras Classification Tutorial](https://www.tensorflow.org/tutorials/keras/classification)
- [Streamlit Documentation](https://docs.streamlit.io/)
