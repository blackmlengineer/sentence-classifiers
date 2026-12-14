from datasets import Dataset, load_dataset
from transformers import Trainer, TrainingArguments

from sentence_classifiers import SentenceClassifier
from sentence_classifiers.losses import CrossEntropyLoss


model = SentenceClassifier.from_encoder(
    "sentence-transformers/all-MiniLM-L6-v2", labels=["NEGATIVE", "POSITIVE"]
)
data = load_dataset("stanfordnlp/imdb")
data = data.map(
    lambda batch: model.tokenizer(
        batch["text"], truncation=True, max_length=model.config.max_seq_length
    ),
    batched=True,
    remove_columns="text",
)

trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="example",
        num_train_epochs=10,
        per_device_train_batch_size=2,
        learning_rate=5e-5,
        report_to="none",
    ),
    train_dataset=data["train"],
    processing_class=model.tokenizer,
    compute_loss_func=CrossEntropyLoss(),
)
trainer.train()

model.save_pretrained("outputs/final")
model = SentenceClassifier.from_pretrained("outputs/final")
print(model.predict(["What a fantastic product", "I want a refund"]))
