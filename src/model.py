"""Tokenizer, 4-bit base model, LoRA and adapter reloading."""
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class ModelLoader:
    def __init__(self, config):
        self.config = config

    def load_tokenizer(self, source: str = None):
        tokenizer = AutoTokenizer.from_pretrained(source or self.config.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        return tokenizer

    def quantization_config(self) -> BitsAndBytesConfig:
        return BitsAndBytesConfig(
            load_in_4bit=self.config.load_in_4bit,
            bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=getattr(torch, self.config.bnb_4bit_compute_dtype),
            bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
        )

    def lora_config(self) -> LoraConfig:
        return LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.lora_target_modules,  # every linear layer except lm_head
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

    def load_base_model(self):
        # dtype=float16: the checkpoint is bfloat16, which the T4 does not support natively.
        return AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            quantization_config=self.quantization_config(),
            device_map={"": 0},
            dtype=torch.float16,
        )

    def load_for_training(self):
        model = self.load_base_model()
        model.config.use_cache = False  # the KV cache conflicts with gradient checkpointing
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=self.config.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        model = get_peft_model(model, self.lora_config())
        self.print_parameters(model)
        return model

    @staticmethod
    def print_parameters(model):
        # PEFT's counter accounts for the packed storage of 4-bit weights.
        trainable, total = model.get_nb_trainable_parameters()
        print(f"Trainable parameters: {trainable:,}")
        print(f"Total parameters:     {total:,}")
        print(f"Trainable share:      {100 * trainable / total:.2f}%")
        return trainable, total

    @staticmethod
    def check_setup(model):
        """Assert that the model is 4-bit and that LoRA is attached correctly."""
        assert getattr(model, "is_loaded_in_4bit", False), "Model is not in 4-bit."
        lora = [n for n, _ in model.named_parameters() if "lora_" in n]
        assert lora, "No LoRA parameters found."
        assert not any("lm_head" in n for n in lora), "lm_head should not be adapted."
        wrong = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
        assert not wrong, f"Non-LoRA parameters are trainable: {wrong[:3]}"
        print(f"4-bit: OK | LoRA tensors: {len(lora)} | only LoRA weights are trainable")

    def load_finetuned(self, adapter_dir: str = None):
        adapter_dir = adapter_dir or self.config.final_model_dir
        tokenizer = self.load_tokenizer(adapter_dir)
        model = PeftModel.from_pretrained(self.load_base_model(), adapter_dir)
        model.config.use_cache = True
        model.eval()
        return model, tokenizer
