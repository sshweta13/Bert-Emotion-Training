# BERT fine-tuning for text emotion classification

This educational research repository demonstrates a fine-tuning workflow for emotion-labeled text using `bert-base-uncased`, PyTorch and Hugging Face Transformers.

[Related Gradio prototype](https://github.com/sshweta13/Multimodal-Emotion-Classifier) · [Portfolio](https://shwetasingh.dev)

## Experiment workflow

1. Load the SMILE Twitter Emotion dataset; filter multi-label rows and uncoded examples.
2. Construct the category-to-index mapping from the retained data.
3. Create a stratified 85/15 training/validation split (random state 17).
4. Tokenize text to a maximum sequence length of 256 tokens.
5. Fine-tune BERT using AdamW and a linear learning-rate schedule.
6. Evaluate validation loss, weighted F1 and per-class accuracy; save checkpoints.

## Files

- [Training notebook](Sentiment_Analysis_with_Deep_Learning_using_BERT.ipynb): complete exploratory workflow.
- [Python script](sentiment_analysis_with_deep_learning_using_bert.py): exported notebook code.
- `requirements.txt`: original dependency list.
- `smile-annotations-final.csv`: dataset file included in the existing repository.

## Dataset and attribution

Wang et al. (2016), *SMILE Twitter Emotion dataset*, figshare. [Dataset citation and source](https://doi.org/10.6084/m9.figshare.3187909.v2). Refer to the original dataset's terms before redistributing or reusing data.

The notebook identifies the training labels and mapping from the data rather than imposing a fixed five-label scheme. Store the exact mapping with any trained checkpoint and verify it when integrating the model into an app.

## Reproducibility and limitations

Run the notebook in an isolated Python environment with compatible versions of PyTorch, Transformers, pandas and scikit-learn. The original experiment uses a validation split, not an independently reserved test set. Class imbalance, duplicate-aware splits, seed placement and checkpoint selection deserve additional evaluation before making generalization claims.

No new performance claims are made here. This repository preserves an educational training workflow; it is not a production-ready emotion service.

[View more projects](https://shwetasingh.dev)
