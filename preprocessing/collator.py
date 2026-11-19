from __future__ import annotations


class DataCollatorCTCWithPadding:
    """Dynamically pad waveforms and CTC labels for a training batch."""

    def __init__(self, processor, padding: bool | str = True) -> None:
        self.processor = processor
        self.padding = padding

    def __call__(self, features: list[dict]) -> dict:
        input_features = [
            {"input_values": feature["input_values"]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt",
        )

        label_features = [
            {"input_ids": feature["labels"]} for feature in features
        ]
        labels_batch = self.processor.tokenizer.pad(
            label_features,
            padding=self.padding,
            return_tensors="pt",
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )
        batch["labels"] = labels
        return batch
