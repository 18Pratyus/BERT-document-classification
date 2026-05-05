import json
import os

DATA_FILE = "data/train_data.json"
LABELS_FILE = "data/labels.json"


class DataManager:
    def __init__(self):
        os.makedirs("data", exist_ok=True)
        self._init_files()

    def _init_files(self):
        if not os.path.exists(DATA_FILE):
            with open(DATA_FILE, "w") as f:
                json.dump([], f)
        if not os.path.exists(LABELS_FILE):
            with open(LABELS_FILE, "w") as f:
                json.dump([], f)

    def get_labels(self) -> list:
        with open(LABELS_FILE) as f:
            return json.load(f)

    def add_label(self, label: str):
        labels = self.get_labels()
        if label not in labels:
            labels.append(label)
            with open(LABELS_FILE, "w") as f:
                json.dump(labels, f)

    def add_training_sample(self, sample_id: str, text: str, label: str, filename: str):
        samples = self._load_samples()
        samples.append({
            "id": sample_id,
            "text": text,
            "label": label,
            "filename": filename
        })
        self._save_samples(samples)

    def get_all_samples(self) -> list:
        return self._load_samples()

    def get_all_samples_summary(self) -> dict:
        samples = self._load_samples()
        return {
            "total": len(samples),
            "by_label": self._count_by_label(samples),
            "samples": [
                {
                    "id": s["id"],
                    "label": s["label"],
                    "filename": s["filename"],
                    "text_preview": s["text"][:120] + "..." if len(s["text"]) > 120 else s["text"]
                }
                for s in samples
            ]
        }

    def get_sample_count(self) -> int:
        return len(self._load_samples())

    def _count_by_label(self, samples: list) -> dict:
        counts = {}
        for s in samples:
            counts[s["label"]] = counts.get(s["label"], 0) + 1
        return counts

    def _load_samples(self) -> list:
        with open(DATA_FILE) as f:
            return json.load(f)

    def _save_samples(self, samples: list):
        with open(DATA_FILE, "w") as f:
            json.dump(samples, f, indent=2)

    def reset(self):
        with open(DATA_FILE, "w") as f:
            json.dump([], f)
        with open(LABELS_FILE, "w") as f:
            json.dump([], f)
