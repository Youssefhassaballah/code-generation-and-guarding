"""Training loop (Hugging Face Trainer) and Weights & Biases tracking."""
import os
from getpass import getpass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import wandb
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from .dataset import MODEL_COLUMNS
from .utils import print_gpu_memory, save_json


def wandb_login() -> None:
    """Use a Colab secret or environment variable, otherwise prompt. Never hardcoded."""
    key = os.environ.get("WANDB_API_KEY")
    if not key:
        try:
            from google.colab import userdata
            key = userdata.get("WANDB_API_KEY")
        except Exception:
            key = None
    if not key:
        key = getpass("Enter your Weights & Biases API key: ")
    wandb.login(key=key)


class SFTTrainer:
    def __init__(self, config, model, tokenizer, train_dataset, val_dataset):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset.select_columns(MODEL_COLUMNS)
        self.val_dataset = val_dataset.select_columns(MODEL_COLUMNS)
        # Pads inputs with pad_token and labels with -100, so padding adds no loss.
        self.collator = DataCollatorForSeq2Seq(
            tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8)
        self.trainer = None

    def smoke_test(self) -> float:
        """One forward, backward and optimizer step. lr=0 leaves the weights unchanged."""
        longest = max(range(len(self.train_dataset)),
                      key=lambda i: len(self.train_dataset[i]["input_ids"]))
        batch = self.collator([self.train_dataset[longest]])
        batch = {k: v.to(self.model.device) for k, v in batch.items()}
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=0.0, weight_decay=0.0)

        self.model.train()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = self.model(**batch).loss
        loss.backward()
        assert torch.isfinite(loss), "Loss is not finite."
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params), "No gradients."
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print(f"Smoke test passed on the longest sample. Loss: {loss.item():.4f}")
        print_gpu_memory("after smoke test")
        return loss.item()

    def init_wandb(self):
        # A saved run id lets a resumed training continue the same W&B run.
        id_file = Path(self.config.output_dir) / "wandb_run_id.txt"
        resuming = id_file.exists() and get_last_checkpoint(self.config.checkpoint_dir)
        run_id = id_file.read_text().strip() if resuming else wandb.util.generate_id()
        id_file.write_text(run_id)
        os.environ["WANDB_PROJECT"] = self.config.wandb_project
        return wandb.init(project=self.config.wandb_project, name=self.config.wandb_run_name,
                          id=run_id, resume="allow", config=self.config.to_dict())

    def training_arguments(self) -> TrainingArguments:
        c = self.config
        return TrainingArguments(
            output_dir=c.checkpoint_dir,
            per_device_train_batch_size=c.per_device_train_batch_size,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=c.gradient_accumulation_steps,
            num_train_epochs=c.num_train_epochs,
            learning_rate=c.learning_rate,
            optim=c.optim,
            lr_scheduler_type=c.lr_scheduler_type,
            warmup_ratio=c.warmup_ratio,
            weight_decay=c.weight_decay,
            max_grad_norm=c.max_grad_norm,
            fp16=c.fp16,
            gradient_checkpointing=c.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=c.logging_steps,
            logging_first_step=True,
            eval_strategy="steps",
            eval_steps=c.eval_steps,
            save_strategy="steps",
            save_steps=c.save_steps,
            save_total_limit=c.save_total_limit,
            label_names=["labels"],  # needed so eval_loss is computed for a PEFT model
            report_to="wandb",
            run_name=c.wandb_run_name,
            seed=c.seed,
            data_seed=c.seed,
        )

    def train(self, resume: bool = True):
        self.init_wandb()
        self.trainer = Trainer(
            model=self.model,
            args=self.training_arguments(),
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            data_collator=self.collator,
            processing_class=self.tokenizer,
        )
        checkpoint = get_last_checkpoint(self.config.checkpoint_dir) if resume else None
        print(f"Resuming from: {checkpoint}" if checkpoint else "Starting a new training run.")

        torch.cuda.reset_peak_memory_stats()
        result = self.trainer.train(resume_from_checkpoint=checkpoint)
        metrics = dict(result.metrics)
        metrics.update(self.trainer.evaluate())
        metrics["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1024**3

        wandb.run.summary.update(metrics)
        save_json(metrics, Path(self.config.output_dir) / "train_metrics.json")
        save_json(self.trainer.state.log_history, Path(self.config.output_dir) / "log_history.json")
        print_gpu_memory("after training")
        return metrics

    def plot_loss(self):
        history = self.trainer.state.log_history
        for key, label in (("loss", "training loss"), ("eval_loss", "validation loss")):
            points = [(h["step"], h[key]) for h in history if key in h]
            if points:
                steps, values = zip(*points)
                plt.plot(steps, values, label=label)
        plt.xlabel("optimizer step")
        plt.ylabel("loss")
        plt.title("SFT loss")
        plt.legend()
        plt.savefig(Path(self.config.output_dir) / "loss_curve.png", dpi=150, bbox_inches="tight")
        plt.show()

    def save_final(self):
        """Save only the LoRA adapter and the tokenizer."""
        self.trainer.model.save_pretrained(self.config.final_model_dir)
        self.tokenizer.save_pretrained(self.config.final_model_dir)
        print(f"Adapter and tokenizer saved to {self.config.final_model_dir}")
