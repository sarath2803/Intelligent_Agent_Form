from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

MODEL_NAME = "Jean-Baptiste/roberta-large-ner-english"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)

ner = pipeline(
    "ner",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple"
)

def extract_entities(text):
    """
    Extract entities and return as a dict:
    {label: [values]}
    """
    raw = ner(text)
    entities = {}
    for ent in raw:
        label = ent["entity_group"]
        entities.setdefault(label, []).append(ent["word"])
    return entities
