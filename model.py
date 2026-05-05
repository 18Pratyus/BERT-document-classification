import torch
import numpy as np
import os
import json
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score

MODEL_DIR = "saved_model"


class DocumentDataset(Dataset):
    def __init__(self, encodings: dict, labels: list):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


class BERTClassifier:
    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.label2id: dict = {}
        self.id2label: dict = {}
        self._trained = False
        self._load_if_exists()

    def _load_if_exists(self):
        label_map_path = os.path.join(MODEL_DIR, "label_map.json")
        if os.path.exists(MODEL_DIR) and os.path.exists(label_map_path):
            try:
                with open(label_map_path) as f:
                    maps = json.load(f)
                self.label2id = maps["label2id"]
                self.id2label = {int(k): v for k, v in maps["id2label"].items()}
                self.tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
                self.model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
                self.model.eval()
                self._trained = True
                print(f"Loaded saved model — labels: {list(self.label2id.keys())}")
            except Exception as e:
                print(f"Could not load saved model: {e}")

    def is_trained(self) -> bool:
        return self._trained

    def train(self, samples: list, labels: list) -> dict:
        self.label2id = {label: i for i, label in enumerate(labels)}
        self.id2label = {i: label for i, label in enumerate(labels)}

        texts = [s["text"] for s in samples]
        label_ids = [self.label2id[s["label"]] for s in samples]

        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
        )

        dataset = DocumentDataset(encodings, label_ids)

        self.model = DistilBertForSequenceClassification.from_pretrained(
            "distilbert-base-uncased",
            num_labels=len(labels),
            id2label=self.id2label,
            label2id=self.label2id,
            ignore_mismatched_sizes=True,
        )

        training_args = TrainingArguments(
            output_dir=MODEL_DIR,
            num_train_epochs=5,
            per_device_train_batch_size=4,
            warmup_steps=10,
            weight_decay=0.01,
            logging_dir="./logs",
            logging_steps=5,
            save_strategy="no",
            use_cpu=not torch.cuda.is_available(),
            report_to="none",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            compute_metrics=self._compute_metrics,
        )

        train_result = trainer.train()

        # Persist model + tokenizer + label map
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.model.save_pretrained(MODEL_DIR)
        self.tokenizer.save_pretrained(MODEL_DIR)
        with open(os.path.join(MODEL_DIR, "label_map.json"), "w") as f:
            json.dump(
                {
                    "label2id": self.label2id,
                    "id2label": {str(k): v for k, v in self.id2label.items()},
                },
                f,
                indent=2,
            )

        self._trained = True
        self.model.eval()

        return {
            "training_loss": round(train_result.training_loss, 4),
            "labels": labels,
            "samples_used": len(samples),
        }

    def predict(self, text: str) -> dict:
        if not self._trained:
            raise ValueError("Model not trained yet.")

        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]

        pred_id = torch.argmax(probs).item()
        all_scores = {self.id2label[i]: round(probs[i].item(), 4) for i in range(len(probs))}

        return {
            "label": self.id2label[pred_id],
            "confidence": round(probs[pred_id].item(), 4),
            "all_scores": all_scores,
        }

    def reset(self):
        self.model = None
        self.tokenizer = None
        self.label2id = {}
        self.id2label = {}
        self._trained = False
        if os.path.exists(MODEL_DIR):
            import shutil
            shutil.rmtree(MODEL_DIR)

    @staticmethod
    def _compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, predictions)}
