import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    """
    Clean and preprocess text data for sentiment analysis.
    
    Steps:
    1. Lowercase conversion
    2. URL removal
    3. Mention and hashtag removal
    4. Special character removal
    5. Tokenization
    6. Stopword removal
    7. Lemmatization
    
    Args:
        text: Raw text string
        
    Returns:
        Cleaned and preprocessed text string
    """
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+", "", text)

    # Remove mentions and hashtags
    text = re.sub(r"@\w+|#\w+", "", text)

    # Remove special characters and numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords and lemmatize
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(tokens)


if __name__ == "__main__":
    # Load dataset
    df = pd.read_csv("data/twitter_training.csv")

    # Clean tweets
    df["clean_tweet"] = df["tweet"].apply(clean_text)

    # Save cleaned dataset
    df.to_csv("data/cleaned_twitter_training.csv", index=False)

    print("Data preprocessing completed successfully!")
    print(f"Total tweets processed: {len(df)}")
    print(f"\nSample cleaned tweets:")
    print(df[["tweet", "clean_tweet"]].head(10).to_string())
