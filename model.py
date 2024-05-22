from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification, pipeline

# Load the sentiment analysis model and tokenizer
sentiment_tokenizer = AutoTokenizer.from_pretrained("cardiffnlp/twitter-xlm-roberta-base-sentiment")
sentiment_model = AutoModelForSequenceClassification.from_pretrained("cardiffnlp/twitter-xlm-roberta-base-sentiment")

# Load the NER model and tokenizer with from_tf=True
entity_tokenizer = AutoTokenizer.from_pretrained("jplu/tf-xlm-r-ner-40-lang")
entity_model = AutoModelForTokenClassification.from_pretrained("jplu/tf-xlm-r-ner-40-lang", from_tf=True)

# Define the sentiment analysis pipeline
sentiment_pipeline = pipeline("sentiment-analysis", model=sentiment_model, tokenizer=sentiment_tokenizer)

# Define the NER pipeline
ner_pipeline = pipeline("ner", model=entity_model, tokenizer=entity_tokenizer)

def analyze_text(text):
    # Get NER results
    ner_results = ner_pipeline(text)
    
    # Get Sentiment results
    sentiment_results = sentiment_pipeline(text)
    
    # Extract entities and their labels
    entities = [(result['word'], result['entity']) for result in ner_results]
    
    # Extract sentiment
    sentiment = sentiment_results[0]['label']
    
    return entities, sentiment

# Test the function
text = "Barack Obama was born in Hawaii and is a great president."

entities, sentiment = analyze_text(text)
print("Entities:", entities)
print("Sentiment:", sentiment)
