"""Load, clean, format, tokenize and split the code dataset."""
from collections import Counter
from pathlib import Path

from datasets import Dataset, load_dataset

from .utils import get_logger, save_json

logger = get_logger()

MODEL_COLUMNS = ["input_ids", "attention_mask", "labels"]
MIN_OUTPUT_CHARS = 10


class SFTDataset:
    # Accepted names for each role; resolved against the columns that really exist.
    COLUMN_CANDIDATES = {
        "instruction": ["instruction", "prompt", "question"],
        "input": ["input", "context"],
        "output": ["output", "response", "completion", "answer"],
    }

    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.raw = None
        self.columns = {}
        self.train_dataset = None
        self.val_dataset = None
        self.report = {}
        self.train_examples = []  # readable text of the training records

    # ---------- loading ----------
    def load(self):
        self.raw = load_dataset(self.config.dataset_name, split="train")
        print(f"Available rows: {len(self.raw)}")
        print(f"Columns: {self.raw.column_names}")
        self.columns = self._resolve_columns(self.raw.column_names)
        print(f"Column mapping: {self.columns}")
        return self.raw

    def _resolve_columns(self, names):
        mapping = {}
        for role, candidates in self.COLUMN_CANDIDATES.items():
            found = next((c for c in candidates if c in names), None)
            if found is None and role != "input":
                raise ValueError(f"No column for '{role}' in {names}. Update COLUMN_CANDIDATES.")
            mapping[role] = found
        return mapping

    def show_samples(self, n: int = 3):
        for i in range(n):
            print(f"\n----- Row {i} -----")
            for name in self.raw.column_names:
                print(f"[{name}] {str(self.raw[i][name])[:400]!r}")

    # ---------- cleaning ----------
    def _field(self, record, role) -> str:
        column = self.columns.get(role)
        value = record.get(column) if column else None
        return value.strip() if isinstance(value, str) else ""

    def clean(self):
        """Return valid unique records and count everything that was removed."""
        removed = Counter()
        seen = set()
        records = []
        for row in self.raw:
            instruction = self._field(row, "instruction")
            extra = self._field(row, "input")
            output = self._field(row, "output")
            if not instruction or not output:
                removed["empty_instruction_or_output"] += 1
                continue
            if len(output) < MIN_OUTPUT_CHARS:
                removed["output_too_short"] += 1
                continue
            # The repository stores the data as both .json and .jsonl,
            # so every record can show up twice.
            key = (instruction, output)
            if key in seen:
                removed["duplicate"] += 1
                continue
            seen.add(key)
            records.append({"instruction": instruction, "input": extra, "output": output})
        self.report = {"raw_rows": len(self.raw), "removed": dict(removed),
                       "valid_unique_rows": len(records)}
        print(f"Removed records: {dict(removed)}")
        print(f"Valid unique records: {len(records)}")
        return records

    # ---------- formatting and tokenization ----------
    def build_messages(self, record):
        user, answer = record["instruction"], record["output"]
        extra = record["input"]
        if extra and self.config.input_role == "response_intro":
            answer = f"{extra}\n{answer}"
        elif extra and self.config.input_role == "context":
            user = f"{user}\n\n{extra}"
        return [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]

    def tokenize_record(self, record):
        """Tokenize one record with completion-only labels. None if too long."""
        messages = self.build_messages(record)
        prompt_text = self.tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True)
        full_text = self.tokenizer.apply_chat_template(messages, tokenize=False)
        if not full_text.startswith(prompt_text):
            raise ValueError("The chat template prompt is not a prefix of the full conversation.")

        # Cut after the final <|im_end|> so the answer ends on the stop token.
        end = self.tokenizer.eos_token
        answer_text = full_text[len(prompt_text):]
        answer_text = answer_text[: answer_text.rindex(end) + len(end)]

        # Tokenizing the two parts separately keeps the boundary exact.
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        answer_ids = self.tokenizer(answer_text, add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + answer_ids
        if len(input_ids) > self.config.max_length:
            return None  # truncating would teach the model to stop mid-program

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prompt_ids) + answer_ids,
            "prompt_length": len(prompt_ids),
        }

    def prepare(self):
        if self.raw is None:
            self.load()
        records = self.clean()
        shuffled = Dataset.from_list(records).shuffle(seed=self.config.seed)

        needed = self.config.num_train_samples + self.config.num_val_samples
        features, kept = [], []
        too_long = 0
        for record in shuffled:
            item = self.tokenize_record(record)
            if item is None:
                too_long += 1
                continue
            features.append(item)
            kept.append(record)
            if len(features) == needed:
                break

        if len(features) < needed:
            raise ValueError(f"Only {len(features)} usable samples; {needed} are required.")

        n = self.config.num_train_samples
        self.train_dataset = Dataset.from_list(features[:n])
        self.val_dataset = Dataset.from_list(features[n:])
        self.train_examples = kept[:n]

        self.report.update({
            "skipped_over_max_length": too_long,
            "train_samples": len(self.train_dataset),
            "val_samples": len(self.val_dataset),
            "column_mapping": self.columns,
        })
        save_json(self.report, Path(self.config.output_dir) / "dataset_report.json")
        print(f"Skipped (longer than {self.config.max_length} tokens): {too_long}")
        print(f"Train: {len(self.train_dataset)} | Validation: {len(self.val_dataset)}")
        return self.train_dataset, self.val_dataset

    # ---------- verification ----------
    def verify_masking(self, index: int = 0):
        """Show which text is masked and assert that only the answer has labels."""
        item = self.train_dataset[index]
        ids, labels, n = item["input_ids"], item["labels"], item["prompt_length"]

        assert len(ids) == len(labels) <= self.config.max_length
        assert all(x == -100 for x in labels[:n]), "A prompt token is not masked."
        assert labels[n:] == ids[n:], "Answer labels differ from the input ids."
        assert ids[-1] == self.tokenizer.eos_token_id, "Answer does not end with EOS."
        prompt = self.tokenizer.decode(ids[:n])
        assert prompt.endswith("<|im_start|>assistant\n")

        print("===== MASKED (label = -100) =====")
        print(prompt)
        print("===== LEARNED (loss computed here) =====")
        print(self.tokenizer.decode([t for t in labels if t != -100]))
        print(f"\nMasked tokens: {n} | Loss tokens: {len(ids) - n}")

        for split in (self.train_dataset, self.val_dataset):
            for row in split:
                p = row["prompt_length"]
                assert set(row["labels"][:p]) == {-100}
                assert -100 not in row["labels"][p:]
        print("Masking verified on every train and validation sample.")
