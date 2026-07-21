# Project Report — Intelligent Chatbot Using NLP

## Objective

Develop a chatbot that understands a user's message, identifies its conversational purpose, and produces a relevant response through a simple browser interface.

## Dataset

The supplied archive was extracted into `data/` without modification. It includes 11,118 training conversations plus validation and test splits. Each row contains a multi-turn `dialog`, an `act` sequence, and an `emotion` sequence. The project uses consecutive dialogue turns to create supervised message/response pairs and uses the act labels for dialogue-act recognition.

## NLP preprocessing

`preprocess.py` uses `ast.literal_eval` rather than unsafe evaluation to parse each dialogue list. NLTK's no-download `wordpunct_tokenize` lowercases and tokenises text; the script then standardises spacing and punctuation and removes blank turns. Malformed list representations have a conservative regex fallback so one bad row does not halt training.

## Model design

The application deliberately uses classical NLP because it is fast to train, easy to inspect, and appropriate for the available conversational dataset:

- TF-IDF with unigrams and bigrams represents each message.
- Cosine nearest-neighbour search retrieves the response paired with the closest training message.
- Logistic regression predicts the annotation's dialogue act.
- A confidence threshold avoids returning unrelated retrievals; conversational fallbacks cover low-confidence requests.

## User interface

The Flask application provides a responsive single-page chat experience. Users can send a message and see the response with intent, predicted act, and match confidence. The interface calls a small `POST /api/chat` endpoint, keeping presentation and NLP inference separate.

## Evaluation plan

1. Train only on `train.csv`.
2. Build validation pairs from `validation.csv` with the preprocessing script.
3. Compare the predicted dialogue act against its source label using standard accuracy and per-class precision/recall.
4. Manually rate whether retrieved responses are contextually appropriate on validation/test messages.
5. Inspect low-confidence cases, then add examples or revise the normalisation and threshold.

## Limitations

Retrieval selects from responses seen in the training data, so it cannot compose new facts or maintain long multi-turn memory. It should be presented as a conversational NLP demonstration, not an authoritative assistant. A production version would add safety filters, context management, analytics, and a generative model where appropriate.
