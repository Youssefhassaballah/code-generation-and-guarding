# Member 1: QLoRA Supervised Fine-Tuning (NLP Lab 4, Part I)

Fine-tunes `Qwen/Qwen2-1.5B-Instruct` on `flytech/python-codes-25k` for Python code generation.
DPO is not included.

**Status: this code has been written but never executed.** Nothing here (imports, preprocessing,
training, evaluation) is verified yet. Use the checklist at the bottom.

## Run it on Colab

1. Upload the `member_1_sft` folder to `/content/` or to Google Drive.
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Open `sft_training.ipynb` and set `PROJECT_DIR` in the first code cell if needed.
4. Add a Colab secret named `WANDB_API_KEY`, or paste the key when prompted.
5. Run the cells in order. If pip asks for a session restart, restart and run again from the top.

To keep checkpoints after a disconnect, set `output_dir` to a Drive folder (see the config cell).
Running the training cell again resumes from the latest checkpoint.

## Dataset format and preprocessing

The dataset card lists four columns: `instruction` (the task), `input` (a short introduction to the
answer, or empty), `output` (Python code) and `text` (all combined). The code checks the real
columns at load time, and the notebook prints sample rows so you can confirm this.

1. Drop rows with an empty instruction or output, or an output under 10 characters.
2. Drop duplicates. The repository holds both a `.json` and a `.jsonl` copy.
3. Shuffle with seed 42.
4. Build `system / user / assistant` messages with Qwen2's chat template. `input` is placed at the
   start of the assistant answer (change `input_role` if the samples show otherwise).
5. Skip samples over 1024 tokens rather than truncate them, so no program is cut in half.
6. Take 2,000 training and 200 validation samples. All removals are printed and saved to
   `outputs/dataset_report.json`.

## Completion-only loss

```
tokens: <|im_start|>system ... user ... <|im_start|>assistant\n | def add(a, b): ... <|im_end|>
labels: -100 -100 ................................... -100      | real token ids
```

PyTorch cross-entropy ignores the label `-100`, so only the answer adds to the loss. The model
still reads the prompt. `<|im_end|>` stays in the labels so the model learns when to stop.
The prompt and answer are tokenized separately, which keeps the boundary exact.

## Hyperparameters

| Parameter | Value | Source |
|---|---|---|
| per_device_train_batch_size | 1 | lab |
| gradient_accumulation_steps | 4 | lab |
| num_train_epochs | 1 | lab |
| learning_rate | 2e-4 | lab |
| optim | paged_adamw_8bit | lab |
| max_length | 1024 | lab |
| LoRA r / target_modules | 16 / all-linear | lab |
| Quantization | 4-bit NF4, float16, double quant | lab |
| lora_alpha / lora_dropout | 32 / 0.05 | our choice |
| Scheduler / warmup | cosine / 5% | our choice |
| weight_decay / max_grad_norm | 0.01 / 1.0 | our choice |
| Precision | fp16 | T4 |

2,000 samples / (batch 1 x accumulation 4) = 500 optimizer steps.

## Evaluation

Ten prompts, generated greedily. Each answer gets a syntax check and, if it passes a static safety
filter, runs with assertions in a separate process with time, memory and file-size limits. The
notebook also scores the base model (adapter disabled) so you can compare.

- Ten prompts give only a rough signal, not a benchmark.
- `passed = None` means the code was blocked by the safety filter and not run. Read it by hand.
- The safeguards are not a real sandbox. Set `execute_generated_code=False` to turn execution off.

## Known compatibility limitations

- The pinned versions were chosen to work together but have not been installed or tested together.
  Colab updates its Python and torch versions, so check the first cells for errors.
- `transformers` is pinned to 4.x; 5.x changes several APIs.
- The T4 has no native bfloat16, so the model uses float16.
- Results may differ slightly between runs even with a fixed seed.

## Validation checklist (all still to be done)

- [ ] Packages install and all `src` modules import
- [ ] Column names and the meaning of `input` match the sample rows
- [ ] 2,000 training and 200 validation samples are produced
- [ ] The masking check passes and the printed split looks right
- [ ] The model loads in 4-bit and only LoRA weights are trainable
- [ ] The smoke test passes
- [ ] Training finishes and the loss appears in W&B
- [ ] The saved adapter reloads and generates code
