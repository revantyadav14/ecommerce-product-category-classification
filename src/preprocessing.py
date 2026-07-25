import re
import nltk
from nltk.corpus import stopwords

# Download stopwords list (only needs to run once, but safe to leave here —
# it does nothing if already downloaded)
nltk.download('stopwords', quiet=True)

STOPWORDS = set(stopwords.words('english'))


def clean_text(text: str) -> str:
    """
    Clean raw product description text for classical ML (TF-IDF) models.

    Steps:
    1. Remove CSS rules (selector + braces together)
    2. Remove HTML tags
    3. Fix/remove encoding artifacts (mojibake like 'ÃÂÂ')
    4. Lowercase
    5. Remove punctuation (keep letters, numbers, spaces)
    6. Normalize whitespace
    7. Remove English stopwords
    """
    text = str(text)

    text = re.sub(r'[#.][\w-]+[^{}]*\{[^{}]*\}', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'Ã[^\s]*', ' ', text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stopwords
    words = text.split()
    words = [w for w in words if w not in STOPWORDS]
    text = ' '.join(words)

    return text
