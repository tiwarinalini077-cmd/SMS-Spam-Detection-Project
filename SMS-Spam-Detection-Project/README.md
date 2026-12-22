# AI-Based SMS Spam Detection System

A beginner-friendly machine-learning project that classifies SMS messages as **spam** or **ham (not spam)** using TF-IDF features and a Multinomial Naive Bayes classifier.

## Project files

- `data_preprocessing.py` — downloads, loads and cleans the SMS dataset.
- `train_model.py` — splits the data, creates TF-IDF features, trains the model and saves it.
- `evaluate_model.py` — evaluates the trained model.
- `predict.py` — tests the model on sample messages.
- `app.py` — provides a Streamlit interface.
- `requirements.txt` — lists Python dependencies.

## Run in VS Code

Open a terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
python train_model.py
python evaluate_model.py
python predict.py
python -m streamlit run app.py
```

On first training, the dataset is downloaded automatically. Training creates `spam_model.pkl` and `tfidf_vectorizer.pkl`.

The Streamlit app opens at `http://localhost:8501`.

## Notes

This is an educational SMS-classification prototype using the UCI SMS Spam Collection dataset. It is not an email detector and should not be treated as a guaranteed spam filter.
