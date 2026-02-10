# from transformers import pipeline

# summarizer = pipeline(
#     "summarization",
#     model="facebook/bart-large-cnn"
# )

# def summarize_text(text):
#     summary = summarizer(
#         text,
#         max_length=130,
#         min_length=40,
#         do_sample=False
#     )
#     return summary[0]["summary_text"]

# import torch
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# MODEL_NAME = "facebook/bart-large-cnn"

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# def summarize_text(text):
#     # Safety for BART token limit
#     text = text[:3000]

#     inputs = tokenizer(
#         text,
#         return_tensors="pt",
#         truncation=True
#     )

#     with torch.no_grad():
#         summary_ids = model.generate(
#             inputs["input_ids"],
#             max_length=130,
#             min_length=40,
#             num_beams=4
#         )

#     return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "facebook/bart-large-cnn"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

def summarize_text(text):
    prompt = (
        "Summarize the following insurance claim in 2 sentences. "
        "Mention what happened to the vehicle and the claim status.\n\n"
        f"{text}"
    )

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=120,
            min_length=40,
            num_beams=4
        )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)
