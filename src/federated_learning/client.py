import inspect
import os
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from transformers.data.data_collator import pad_without_fast_tokenizer_warning

from src.utils.hf import hf_from_pretrained_kwargs, hf_set_dtype_arg
from src.utils.peft_utils import prepare_peft_model_for_mixed_precision


def validate_client_qlora(config: dict) -> None:
    """Check the requirements of supervised client-side QLoRA."""
    if not config.get("client_qlora", False):
        return
    training_task = str(config.get("training_task", "")).strip().lower()
    if not config.get("lora") or training_task != "sequence_classification":
        raise ValueError("client_qlora requires lora=true and training_task=sequence_classification.")
    if not torch.cuda.is_available():
        raise RuntimeError("client_qlora requires a CUDA GPU. No CUDA device is available in this session.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Select one GPU with CUDA_VISIBLE_DEVICES for client_qlora to keep the local batch size per client."
        )


def derive_client_seed(config: dict, round_num: int, client_id: int) -> int:
    """Return the deterministic seed assigned to one client attempt."""

    base_seed = int(config.get("random_seed", 42))
    return base_seed + (int(round_num) * 1000) + int(client_id)


@dataclass
class CausalLMDataCollatorWithPadding:
    """
    Dynamic padding + label masking for causal language modeling.

    We intentionally mask padded positions using attention_mask (not pad_token_id),
    because this project sets pad_token = eos_token for GPT-like tokenizers.
    """

    tokenizer: Any
    pad_to_multiple_of: int | None = None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        batch = pad_without_fast_tokenizer_warning(
            self.tokenizer,
            features,
            padding=True,
            return_tensors="pt",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


class FedProxTrainer(Trainer):
    """
    Custom Trainer that implements FedProx by adding a proximal term to the loss.

    FedProx adds a regularization term that penalizes deviation from the global model:
    L_total = L_task + (mu/2) * ||w - w_global||^2

    This helps reduce client drift in non-IID scenarios.
    Reference: https://arxiv.org/abs/1812.06127
    """

    def __init__(self, global_state_dict=None, fedprox_mu=0.01, **kwargs):
        super().__init__(**kwargs)
        self.global_state_dict = global_state_dict
        self.fedprox_mu = float(fedprox_mu)
        if self.fedprox_mu < 0:
            raise ValueError("fedprox_mu must be non-negative")

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Compute the total loss = task loss + proximal term.
        """
        # Compute standard task loss
        outputs = model(**inputs)
        task_loss = outputs.loss

        # Add proximal term if FedProx is enabled (mu > 0 and global weights available)
        if self.fedprox_mu > 0 and self.global_state_dict is not None:
            proximal_loss = 0.0
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.global_state_dict:
                    global_param = self.global_state_dict[name].to(param.device)
                    proximal_loss += ((param - global_param) ** 2).sum()

            total_loss = task_loss + (self.fedprox_mu / 2.0) * proximal_loss
        else:
            total_loss = task_loss

        return (total_loss, outputs) if return_outputs else total_loss


class ClientTrainer:
    """
    Manages the training process for a single client in a federated learning round.
    """

    def __init__(self, client_id, config, gpu_id=0):
        self.client_id = client_id
        self.config = config
        self.gpu_id = gpu_id  # Armazena o ID da GPU
        self.model_name = config["model_name"]
        self.use_lora = config["lora"]
        self.training_task = str(
            config.get("training_task", "causal_lm")
        ).strip().lower()
        if self.training_task not in {
            "causal_lm",
            "masked_lm",
            "sequence_classification",
        }:
            raise ValueError(
                "Unsupported training_task. Use causal_lm, masked_lm or "
                "sequence_classification."
            )
        self.last_training_metrics = {}
        self.resource_monitor = None

    def _telemetry_synchronize_cuda(self):
        """Synchronize timing boundaries only when telemetry requests it."""
        if not self.config.get("telemetry_enabled", False):
            return
        if not self.config.get("telemetry_synchronize_cuda", True):
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.gpu_id)

    def _resolve_train_model_dtype(self):
        dtype_name = str(self.config.get("train_torch_dtype", "auto")).strip().lower()
        if dtype_name in ("", "auto"):
            if torch.cuda.is_available():
                return torch.float16
            return None
        if dtype_name in ("float16", "fp16", "half"):
            return torch.float16
        if dtype_name in ("bfloat16", "bf16"):
            return torch.bfloat16
        if dtype_name in ("float32", "fp32", "float"):
            return torch.float32
        raise ValueError(
            "Unsupported train_torch_dtype. Use auto, float16, bfloat16 or float32."
        )

    def _resolve_trainer_precision_flags(self):
        precision = str(
            self.config.get("train_mixed_precision", "auto")
        ).strip().lower()
        train_dtype = self._resolve_train_model_dtype()
        if not torch.cuda.is_available():
            return False, False

        if precision in ("none", "no", "false", "off"):
            return False, False
        if precision == "bf16":
            return False, True
        if precision == "fp16":
            return True, False
        if precision != "auto":
            raise ValueError(
                "Unsupported train_mixed_precision. Use auto, fp16, bf16 or none."
            )

        if train_dtype == torch.bfloat16:
            return False, True
        if train_dtype == torch.float16:
            return True, False
        return False, False

    def _prepare_peft_model_for_mixed_precision_training(self, model):
        target_dtype = self._resolve_train_model_dtype()
        prepare_peft_model_for_mixed_precision(model, target_dtype)

    def _resolve_model_load_dtype(self):
        """Keep FP32 master weights for full fine-tuning under AMP."""

        target_dtype = self._resolve_train_model_dtype()
        use_fp16, use_bf16 = self._resolve_trainer_precision_flags()
        if not self.use_lora and (use_fp16 or use_bf16):
            return torch.float32
        return target_dtype

    def _resolve_optimizer(self) -> str:
        configured = self.config.get("trainer_optim")
        if configured:
            return str(configured)
        if not torch.cuda.is_available():
            return "adamw_torch"
        return "paged_adamw_8bit"

    def _validate_trainable_param_dtypes(self, model, *, use_fp16: bool, use_bf16: bool):
        trainable = [
            (name, param)
            for name, param in model.named_parameters()
            if param.requires_grad
        ]
        if not trainable:
            raise RuntimeError(
                "No trainable parameters were found on the client model. "
                "This would make local training a no-op."
            )

        counts = Counter(str(param.dtype) for _, param in trainable)
        print(f"  Trainable dtype summary: {dict(counts)}")

        if (use_fp16 or use_bf16) and self.use_lora:
            offenders = [
                (name, str(param.dtype))
                for name, param in trainable
                if param.dtype != torch.float32
            ]
            if offenders:
                sample = ", ".join(f"{name}={dtype}" for name, dtype in offenders[:5])
                mode = "fp16" if use_fp16 else "bf16"
                raise RuntimeError(
                    f"Invalid mixed-precision setup for {mode}: trainable PEFT parameters "
                    f"must be float32, but found {len(offenders)} offending tensors. "
                    f"Examples: {sample}"
                )
        elif use_fp16 or use_bf16:
            offenders = [
                (name, str(param.dtype))
                for name, param in trainable
                if param.dtype != torch.float32
            ]
            if offenders:
                sample = ", ".join(f"{name}={dtype}" for name, dtype in offenders[:5])
                raise RuntimeError(
                    "Invalid mixed-precision full fine-tuning setup: model master "
                    "weights must be float32 when Trainer AMP is enabled. "
                    f"Found {len(offenders)} offending tensors. Examples: {sample}"
                )

    def _load_qlora_model(self, model_path, hf_kwargs, train_dtype, device):
        from bitsandbytes.nn import Linear4bit
        from peft import PeftConfig
        from transformers import BitsAndBytesConfig

        from src.utils.peft_utils import install_modules_to_save_dtype_bridges

        adapter_config = PeftConfig.from_pretrained(model_path)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=train_dtype,
            # The 4-bit loader also uses this field for modules it must leave dense.
            llm_int8_skip_modules=adapter_config.modules_to_save,
        )
        backbone = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=int(self.config.get("num_labels", 2)),
            quantization_config=quantization_config,
            device_map={"": device},
            **hf_kwargs,
        )
        quantized_layers = sum(
            isinstance(module, Linear4bit) and module.weight.bnb_quantized
            for module in backbone.modules()
        )
        if not quantized_layers:
            raise RuntimeError("QLoRA client did not load any quantized 4-bit layers.")

        use_gradient_checkpointing = bool(self.config.get("gradient_checkpointing", False))
        if use_gradient_checkpointing:
            if hasattr(backbone, "config") and hasattr(backbone.config, "use_cache"):
                backbone.config.use_cache = False
            backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(backbone, "enable_input_require_grads"):
                backbone.enable_input_require_grads()

        # Cast only wrapped trainable modules (e.g. score) to FP32 before PEFT
        # clones them; frozen embeddings and norms remain in train_dtype.
        for mod_name in adapter_config.modules_to_save or ():
            if hasattr(backbone, mod_name):
                getattr(backbone, mod_name).to(torch.float32)

        model = PeftModel.from_pretrained(
            backbone, model_path, config=adapter_config, is_trainable=True, torch_device=device
        )
        for param in model.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()
        install_modules_to_save_dtype_bridges(model)
        print(
            f"  QLoRA on {device}: {quantized_layers} NF4 layers, "
            f"double quantization, compute={train_dtype}, "
            f"gradient_checkpointing={use_gradient_checkpointing}"
        )
        return model

    def _load_model_for_training(self, round_num):
        """Loads the global model from the previous round and prepares it for training."""
        hf_kwargs = hf_from_pretrained_kwargs(self.config)
        train_dtype = self._resolve_model_load_dtype()
        hf_kwargs = hf_set_dtype_arg(hf_kwargs, train_dtype)
        model_path = os.path.join(
            self.config["results_path"],
            self.config["simulation_name"],
            f"round_{round_num - 1}",
            "global_model",
        )
        print(f"Client {self.client_id}: Loading model from {model_path}")

        if self.config.get("client_qlora", False):
            validate_client_qlora(self.config)
            return self._load_qlora_model(model_path, hf_kwargs, train_dtype, f"cuda:{self.gpu_id}")

        legacy_4bit = bool(self.config.get("legacy_4bit_training", False))

        if self.training_task == "sequence_classification":
            if self.use_lora:
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name,
                    num_labels=int(self.config.get("num_labels", 2)),
                    **hf_kwargs,
                )
                if torch.cuda.is_available():
                    model = model.to(f"cuda:{self.gpu_id}")
                model = PeftModel.from_pretrained(model, model_path, is_trainable=True)
                self._prepare_peft_model_for_mixed_precision_training(model)
            else:
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_path,
                    num_labels=int(self.config.get("num_labels", 2)),
                    **hf_kwargs,
                )
        elif self.training_task == "masked_lm":
            if self.use_lora:
                model = AutoModelForMaskedLM.from_pretrained(
                    self.model_name, **hf_kwargs
                )
                if torch.cuda.is_available():
                    model = model.to(f"cuda:{self.gpu_id}")
                model = PeftModel.from_pretrained(model, model_path, is_trainable=True)
                self._prepare_peft_model_for_mixed_precision_training(model)
            else:
                model = AutoModelForMaskedLM.from_pretrained(model_path, **hf_kwargs)
        else:  # causal_lm
            if self.use_lora:
                extra_kwargs = {}
                if legacy_4bit:
                    # Match legado/utils.py quantization_config (NF4 4-bit).
                    extra_kwargs.update(
                        {
                            "load_in_4bit": True,
                            "bnb_4bit_quant_type": "nf4",
                            "bnb_4bit_use_double_quant": True,
                        }
                    )
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    **extra_kwargs,
                    **hf_kwargs,
                )
                # In legacy 4-bit mode, avoid forcing .to() (bnb/accelerate handles placement).
                if torch.cuda.is_available() and not legacy_4bit:
                    model = model.to(f"cuda:{self.gpu_id}")
                model = PeftModel.from_pretrained(model, model_path, is_trainable=True)
                self._prepare_peft_model_for_mixed_precision_training(model)
            else:
                model = AutoModelForCausalLM.from_pretrained(model_path, **hf_kwargs)

        return model

    def train(self, round_num, learning_rate):
        """
        Executes a single round of training for the client.
        Supports FedProx regularization when fedprox_mu > 0 in config.
        """
        print(
            f"--- Starting training for Client {self.client_id} in Round {round_num} ---"
        )
        training_seed = derive_client_seed(self.config, round_num, self.client_id)
        self.last_training_metrics = {
            "learning_rate": float(learning_rate),
        }

        # 1. Load model and dataset
        self._telemetry_synchronize_cuda()
        model_load_started = time.perf_counter()
        try:
            model = self._load_model_for_training(round_num)
        finally:
            self._telemetry_synchronize_cuda()
            self.last_training_metrics["model_load_seconds"] = (
                time.perf_counter() - model_load_started
            )
            if torch.cuda.is_available():
                self.last_training_metrics["cuda_memory_model_load_bytes"] = float(
                    torch.cuda.memory_allocated(self.gpu_id)
                )
        if bool(self.config.get("legacy_flresults_layout", False)):
            client_dataset_path = os.path.join(
                self.config["results_path"],
                self.config["simulation_name"],
                "round_0",
                f"client_{self.client_id}",
            )
        else:
            client_dataset_path = os.path.join(
                self.config["results_path"],
                self.config["simulation_name"],
                "client_data",
                f"client_{self.client_id}",
            )
        dataset_load_started = time.perf_counter()
        try:
            client_dataset = load_from_disk(client_dataset_path)
        finally:
            self.last_training_metrics["dataset_load_seconds"] = (
                time.perf_counter() - dataset_load_started
            )
        self.last_training_metrics["local_num_samples"] = len(client_dataset)
        if len(client_dataset) == 0:
            print(f"  Client {self.client_id}: No local samples. Skipping training.")
            del model
            torch.cuda.empty_cache()
            return None
        client_dataset = client_dataset.shuffle(seed=training_seed)

        # 2. Capture global model state for FedProx (before training)
        fedprox_mu = float(self.config.get("fedprox_mu", 0.0))
        if fedprox_mu < 0:
            raise ValueError("fedprox_mu must be non-negative")
        global_state_dict = None
        if fedprox_mu > 0:
            # Clone the global model parameters (only trainable ones for efficiency)
            global_state_dict = {
                name: param.data.clone().detach()
                for name, param in model.named_parameters()
                if param.requires_grad
            }
            print(f"  FedProx enabled with mu={fedprox_mu}")

        # 3. Setup Training Arguments
        trainer_setup_started = time.perf_counter()
        legacy_training_args = bool(self.config.get("legacy_training_args", False))
        ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
        dataloader_num_workers = int(self.config.get("dataloader_num_workers", 0))
        dataloader_pin_memory = bool(self.config.get("dataloader_pin_memory", True))
        dataloader_persistent_workers = bool(
            self.config.get("dataloader_persistent_workers", False)
        )
        max_steps = int(self.config.get("max_steps", -1))
        num_train_epochs = float(self.config.get("num_train_epochs", 1.0))
        logging_steps = int(self.config.get("logging_steps", 1000))
        warmup_steps = self.config.get("warmup_steps")
        warmup_ratio = self.config.get("warmup_ratio")
        use_fp16, use_bf16 = self._resolve_trainer_precision_flags()
        optimizer_name = self._resolve_optimizer()
        self._validate_trainable_param_dtypes(
            model, use_fp16=use_fp16, use_bf16=use_bf16
        )

        def _maybe_set_dataloader_args(kwargs):
            if "dataloader_num_workers" in ta_params:
                kwargs["dataloader_num_workers"] = dataloader_num_workers
            if "dataloader_pin_memory" in ta_params:
                kwargs["dataloader_pin_memory"] = dataloader_pin_memory
            if "dataloader_persistent_workers" in ta_params:
                kwargs["dataloader_persistent_workers"] = (
                    dataloader_persistent_workers and dataloader_num_workers > 0
                )
            return kwargs

        def _maybe_set_warmup_args(kwargs):
            # Prefer warmup_steps because warmup_ratio is deprecated in the
            # transformers version used in this environment.
            if warmup_steps is not None and "warmup_steps" in ta_params:
                kwargs["warmup_steps"] = int(warmup_steps)
            elif warmup_ratio is not None and "warmup_ratio" in ta_params:
                kwargs["warmup_ratio"] = float(warmup_ratio)
            return kwargs

        def _maybe_set_seed_args(kwargs):
            if "seed" in ta_params:
                kwargs["seed"] = training_seed
            if "data_seed" in ta_params:
                kwargs["data_seed"] = training_seed
            return kwargs

        if legacy_training_args:
            # transformers renamed evaluation_strategy -> eval_strategy (>=4.57)
            eval_key = (
                "eval_strategy"
                if "eval_strategy" in ta_params
                else "evaluation_strategy"
            )

            ta_kwargs = {
                "output_dir": "./fl-results",
                "logging_steps": logging_steps,
                "learning_rate": learning_rate,
                "weight_decay": 0.01,
                "num_train_epochs": num_train_epochs,
                "save_steps": 1000,
                "fp16": use_fp16,
                "bf16": use_bf16,
                "optim": optimizer_name,
                "per_device_train_batch_size": self.config["batch_size"],
                "gradient_accumulation_steps": self.config.get(
                    "gradient_accumulation_steps", 1
                ),
                "lr_scheduler_type": self.config.get(
                    "trainer_lr_scheduler_type", self.config["lr_scheduler_type"]
                ),
                "max_grad_norm": float(self.config.get("max_grad_norm", 1.0)),
                "save_strategy": "no",
            }
            if max_steps > 0:
                ta_kwargs["max_steps"] = max_steps
                ta_kwargs[eval_key] = "steps"
                ta_kwargs["eval_steps"] = max_steps + 1
            else:
                ta_kwargs["max_steps"] = -1
                ta_kwargs[eval_key] = "no"
            ta_kwargs = _maybe_set_warmup_args(ta_kwargs)
            ta_kwargs = _maybe_set_dataloader_args(ta_kwargs)
            ta_kwargs = _maybe_set_seed_args(ta_kwargs)
            training_args = TrainingArguments(**ta_kwargs)
        else:
            ta_kwargs = {
                "output_dir": os.path.join(
                    self.config["results_path"],
                    self.config["simulation_name"],
                    "client_training_output",
                ),
                "logging_steps": logging_steps,
                "learning_rate": learning_rate,
                "weight_decay": 0.01,
                "fp16": use_fp16,
                "bf16": use_bf16,
                "optim": optimizer_name,
                "per_device_train_batch_size": self.config["batch_size"],
                "gradient_accumulation_steps": self.config.get(
                    "gradient_accumulation_steps", 1
                ),
                "lr_scheduler_type": self.config.get(
                    "trainer_lr_scheduler_type", self.config["lr_scheduler_type"]
                ),
                "max_grad_norm": float(self.config.get("max_grad_norm", 1.0)),
                "save_strategy": "no",  # We save manually
                "num_train_epochs": num_train_epochs,
            }
            if max_steps > 0:
                ta_kwargs["max_steps"] = max_steps
            else:
                ta_kwargs["max_steps"] = -1
            ta_kwargs = _maybe_set_warmup_args(ta_kwargs)
            ta_kwargs = _maybe_set_dataloader_args(ta_kwargs)
            ta_kwargs = _maybe_set_seed_args(ta_kwargs)
            training_args = TrainingArguments(**ta_kwargs)

        legacy_eval_enabled = False
        if legacy_training_args:
            eval_attr = (
                getattr(training_args, "eval_strategy", None)
                if hasattr(training_args, "eval_strategy")
                else getattr(training_args, "evaluation_strategy", "no")
            )
            eval_mode = getattr(eval_attr, "value", eval_attr)
            legacy_eval_enabled = str(eval_mode) != "no"

        # 4. Setup Trainer (FedProxTrainer if mu > 0, else standard Trainer)
        use_legacy_trainer = self.config.get("use_legacy_trainer", False)
        tr_params = set(inspect.signature(Trainer.__init__).parameters)

        if self.training_task == "sequence_classification":
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, **hf_from_pretrained_kwargs(self.config)
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
            if (
                getattr(model.config, "pad_token_id", None) is None
                and tokenizer.pad_token_id is not None
            ):
                model.config.pad_token_id = tokenizer.pad_token_id

            data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
            trainer_kwargs = {
                "model": model,
                "args": training_args,
                "train_dataset": client_dataset,
                "data_collator": data_collator,
            }
            if legacy_eval_enabled:
                trainer_kwargs["eval_dataset"] = client_dataset
            if use_legacy_trainer:
                if "processing_class" in tr_params:
                    trainer_kwargs["processing_class"] = tokenizer
                elif "tokenizer" in tr_params:
                    trainer_kwargs["tokenizer"] = tokenizer

            if fedprox_mu > 0:
                trainer = FedProxTrainer(
                    global_state_dict=global_state_dict,
                    fedprox_mu=fedprox_mu,
                    **trainer_kwargs,
                )
            else:
                trainer = Trainer(**trainer_kwargs)
        elif self.training_task == "masked_lm":
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, **hf_from_pretrained_kwargs(self.config)
            )
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=tokenizer, mlm=True, mlm_probability=0.15
            )
            trainer_kwargs = {
                "model": model,
                "args": training_args,
                "train_dataset": client_dataset,
                "data_collator": data_collator,
            }
            if legacy_eval_enabled:
                trainer_kwargs["eval_dataset"] = client_dataset
            if fedprox_mu > 0:
                trainer = FedProxTrainer(
                    global_state_dict=global_state_dict,
                    fedprox_mu=fedprox_mu,
                    **trainer_kwargs,
                )
            else:
                trainer = Trainer(**trainer_kwargs)
        else:  # causal_lm
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, **hf_from_pretrained_kwargs(self.config)
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

            # Legacy mode: don't use data_collator (like original utils.py)
            if use_legacy_trainer:
                data_collator = None
            else:
                data_collator = CausalLMDataCollatorWithPadding(tokenizer=tokenizer)

            if fedprox_mu > 0:
                trainer_kwargs = {
                    "model": model,
                    "args": training_args,
                    "train_dataset": client_dataset,
                    "data_collator": data_collator,
                }
                if legacy_eval_enabled:
                    trainer_kwargs["eval_dataset"] = client_dataset
                if use_legacy_trainer:
                    if "processing_class" in tr_params:
                        trainer_kwargs["processing_class"] = tokenizer
                    elif "tokenizer" in tr_params:
                        trainer_kwargs["tokenizer"] = tokenizer

                trainer = FedProxTrainer(
                    global_state_dict=global_state_dict,
                    fedprox_mu=fedprox_mu,
                    **trainer_kwargs,
                )
            else:
                trainer_kwargs = {
                    "model": model,
                    "args": training_args,
                    "train_dataset": client_dataset,
                    "data_collator": data_collator,
                }
                if legacy_eval_enabled:
                    trainer_kwargs["eval_dataset"] = client_dataset
                if use_legacy_trainer:
                    if "processing_class" in tr_params:
                        trainer_kwargs["processing_class"] = tokenizer
                    elif "tokenizer" in tr_params:
                        trainer_kwargs["tokenizer"] = tokenizer

                trainer = Trainer(**trainer_kwargs)

        # 5. Run Training
        self._telemetry_synchronize_cuda()
        trainer_train_started = time.perf_counter()
        self.last_training_metrics["trainer_setup_seconds"] = (
            trainer_train_started - trainer_setup_started
        )
        if self.resource_monitor is not None and hasattr(self.resource_monitor, "begin_phase"):
            self.resource_monitor.begin_phase("train")
        try:
            train_output = trainer.train()
        finally:
            self._telemetry_synchronize_cuda()
            if self.resource_monitor is not None and hasattr(self.resource_monitor, "end_phase"):
                self.resource_monitor.end_phase("train")
            self.last_training_metrics["trainer_train_seconds"] = (
                time.perf_counter() - trainer_train_started
            )
        train_metrics = dict(getattr(train_output, "metrics", {}) or {})
        self.last_training_metrics.update(
            {
                "global_step": int(getattr(train_output, "global_step", 0)),
                "training_loss": float(getattr(train_output, "training_loss", 0.0)),
                "train_runtime_seconds": train_metrics.get("train_runtime"),
                "train_samples_per_second": train_metrics.get(
                    "train_samples_per_second"
                ),
                "train_steps_per_second": train_metrics.get(
                    "train_steps_per_second"
                ),
                "total_flos": train_metrics.get(
                    "total_flos", getattr(trainer.state, "total_flos", None)
                ),
                "epoch": train_metrics.get(
                    "epoch", getattr(trainer.state, "epoch", None)
                ),
                "trainer_fp16": bool(use_fp16),
                "trainer_bf16": bool(use_bf16),
            }
        )
        print(f"--- Client {self.client_id} training complete. ---")

        # 5. Extract LoRA adapters to CPU and return them
        # This prevents VRAM overflow on the server by not returning the whole model.
        self._telemetry_synchronize_cuda()
        extraction_started = time.perf_counter()
        try:
            if self.use_lora:
                cpu_adapters = {
                    name: param.detach().to("cpu").clone()
                    for name, param in model.named_parameters()
                    if param.requires_grad
                }
            else:
                # For full fine-tuning, return the entire state dict on CPU
                cpu_adapters = {
                    name: param.detach().to("cpu").clone()
                    for name, param in model.state_dict().items()
                }
        finally:
            self._telemetry_synchronize_cuda()
            self.last_training_metrics["adapter_extraction_seconds"] = (
                time.perf_counter() - extraction_started
            )

        # Explicitly free up VRAM
        del model
        del trainer
        torch.cuda.empty_cache()

        return cpu_adapters
