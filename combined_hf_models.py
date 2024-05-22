import pandas as pd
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

def split_text(text, max_length=512):
    """Splits the text into chunks of a maximum length."""
    tokens = entity_tokenizer(text, return_tensors='pt', truncation=True, max_length=max_length)['input_ids'][0]
    chunks = [tokens[i:i + max_length] for i in range(0, len(tokens), max_length)]
    return [entity_tokenizer.decode(chunk, skip_special_tokens=True) for chunk in chunks]

def analyze_text(text):
    # Split text if it's too long
    text_chunks = split_text(text)
    
    # Get NER results from the full text
    ner_results = []
    for chunk in text_chunks:
        ner_results.extend(ner_pipeline(chunk))
    
    # Get sentiment results from each chunk
    sentiment_scores = []
    for chunk in text_chunks:
        sentiment_results = sentiment_pipeline(chunk)
        sentiment_scores.append(sentiment_results[0]['score'])
    
    # Calculate average sentiment score
    average_sentiment_score = sum(sentiment_scores) / len(sentiment_scores)
    # Determine sentiment label based on the average score
    if average_sentiment_score > 0.5:
        sentiment = 'positive'
    elif average_sentiment_score < 0.5:
        sentiment = 'negative'
    else:
        sentiment = 'neutral'
    
    # Extract entities and their labels
    entities = [(result['word'], result['entity']) for result in ner_results]
    
    return entities, sentiment

# Read the CSV file
df = pd.read_csv('comments2fastText - Train.csv')

# Initialize lists to store results
text_list = []
entities_list = []
sentiment_list = []

# Iterate over each row in the DataFrame
for index, row in df.iterrows():
    text = row['Text']
    entities, sentiment = analyze_text(text)
    # text_list.append(text)
    entities_list.append(entities)
    sentiment_list.append(sentiment)

# Create a new DataFrame with the results
results_df = pd.DataFrame({
    
    'Entities': entities_list,
    'Sentiment': sentiment_list
})

# Display the results
print(results_df)
