"""All settings for Member 1 (QLoRA SFT) in one place."""
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SFTConfig:
    # Model and data
    base_model: str = "Qwen/Qwen2-1.5B-Instruct"
    dataset_name: str = "flytech/python-codes-25k"
    num_train_samples: int = 2000
    num_val_samples: int = 200
    max_length: int = 1024
    seed: int = 42
    system_prompt: str = "You are a helpful Python programming assistant."
    # How to use the dataset's "input" column. The dataset card describes it as a
    # short introduction to the answer, or empty.
    # "response_intro" | "context" (part of the user turn) | "ignore"
    input_role: str = "response_intro"

    # 4-bit quantization (fixed by the lab)
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = True

    # LoRA (r and target_modules fixed by the lab; alpha and dropout are our choice)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str = "all-linear"

    # Training (first block fixed by the lab)
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    num_train_epochs: int = 1
    learning_rate: float = 2e-4
    optim: str = "paged_adamw_8bit"
    # Our choices
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    fp16: bool = True
    gradient_checkpointing: bool = True
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 100
    save_total_limit: int = 2

    # Weights & Biases
    wandb_project: str = "nlp-lab4-sft"
    wandb_run_name: str = "qwen2-1.5b-qlora-sft"

    # Generation and evaluation
    max_new_tokens: int = 512
    execute_generated_code: bool = True
    execution_timeout: int = 5

    # Output location (point this at Google Drive to survive Colab disconnects)
    output_dir: str = field(default_factory=lambda: str(PROJECT_ROOT / "outputs"))

    def __post_init__(self):
        if self.num_train_samples < 2000:
            raise ValueError("The lab requires at least 2,000 training samples.")
        if self.input_role not in {"response_intro", "context", "ignore"}:
            raise ValueError(f"Unknown input_role: {self.input_role}")

    @property
    def checkpoint_dir(self) -> str:
        return str(Path(self.output_dir) / "checkpoints")

    @property
    def final_model_dir(self) -> str:
        return str(Path(self.output_dir) / "final_model")

    @property
    def evaluation_dir(self) -> str:
        return str(Path(self.output_dir) / "evaluation")

    def to_dict(self) -> dict:
        return asdict(self)
