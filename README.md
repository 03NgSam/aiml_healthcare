# Clinical Notes Segmentation & Embedding

This project processes a synthetic clinical notes dataset, segments the text into sentences, cleans the text, and generates embeddings for further Natural Language Processing (NLP) tasks.
It is designed for working with de-identified or synthetic clinical data (HIPAA compliant).

---

## 📌 Features

* **Sentence Segmentation** using [spaCy](https://spacy.io/)
* **Text Cleaning** to remove special characters, digits, and extra spaces
* **Embedding Generation** using [SentenceTransformers](https://www.sbert.net/)
* Compatible with large synthetic datasets

---

## 📂 Dataset

The project expects a CSV file named:

```
SYNTHETIC_NOTEEVENTS_LARGE.csv
```

The dataset should contain a column:

* `TEXT` → The clinical note text.

---

## ⚙️ Installation

```bash
pip install pandas spacy sentence-transformers
python -m spacy download en_core_web_sm
```

---

## 🚀 Usage

```python
import pandas as pd
import spacy
import re
from sentence_transformers import SentenceTransformer

# Load dataset
df = pd.read_csv("SYNTHETIC_NOTEEVENTS_LARGE.csv")

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Segment into sentences
def segment_text(text):
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents]

df["SEGMENTS"] = df["TEXT"].apply(segment_text)

# Clean sentences
def clean_segments(segment_list):
    cleaned = []
    for sentence in segment_list:
        sent = sentence.lower()
        sent = re.sub(r'[^a-zA-Z\s]', '', sent)  # Remove special characters & digits
        sent = re.sub(r'\s+', ' ', sent).strip()  # Remove extra spaces
        cleaned.append(sent)
    return cleaned

df["CLEAN_SEGMENTS"] = df["SEGMENTS"].apply(clean_segments)

# Generate embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
all_segments = [sent for sublist in df["CLEAN_SEGMENTS"] for sent in sublist]
embeddings = model.encode(all_segments, show_progress_bar=True)
```

---

## 📊 Example Output

| TEXT                                    | SEGMENTS                                   | CLEAN\_SEGMENTS                           |
| --------------------------------------- | ------------------------------------------ | ----------------------------------------- |
| "Patient was admitted to the hospital." | \["Patient was admitted to the hospital."] | \["patient was admitted to the hospital"] |
| "He was prescribed medication."         | \["He was prescribed medication."]         | \["he was prescribed medication"]         |

---

## 📄 License

This project is licensed under the MIT License.

---

**Author:** Samruddi NG


