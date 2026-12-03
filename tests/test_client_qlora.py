import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class ClientQLoRATests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
            from bitsandbytes.nn import Linear4bit
            from src.federated_learning.client import ClientTrainer, validate_client_qlora
        except ModuleNotFoundError as exc:
            self.skipTest(f"QLoRA dependencies are unavailable: {exc}")
        self.torch = torch
        self.linear4bit = Linear4bit
        self.client = ClientTrainer
        self.validate = validate_client_qlora

    def test_qlora_requires_one_visible_cuda_device(self):
        config = {"client_qlora": True, "lora": True, "training_task": "sequence_classification"}
        with patch.object(self.torch.cuda, "is_available", return_value=False):
            self.validate({})
            with self.assertRaisesRegex(RuntimeError, "No CUDA device"):
                self.validate(config)
        with patch.object(self.torch.cuda, "is_available", return_value=True), patch.object(
            self.torch.cuda, "device_count", return_value=2
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA_VISIBLE_DEVICES"):
                self.validate(config)

    def test_trainable_weights_match_dense_checkpoint_and_base_stays_packed(self):
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import LlamaConfig, LlamaForSequenceClassification

        torch = self.torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model_config = LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, num_labels=2, pad_token_id=0,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir) / "base"
            adapter_dir = Path(temp_dir) / "adapter"
            base = LlamaForSequenceClassification(model_config)
            base.save_pretrained(base_dir)
            dense = get_peft_model(base, LoraConfig(
                task_type=TaskType.SEQ_CLS, r=2, lora_alpha=4,
                target_modules=["q_proj", "v_proj"], modules_to_save=["score"],
            ))
            dense.save_pretrained(adapter_dir)
            expected = {name: param.detach() for name, param in dense.named_parameters() if param.requires_grad}
            client = self.client(0, {"model_name": str(base_dir), "lora": True})
            qlora = client._load_qlora_model(adapter_dir, {"dtype": torch.float16}, torch.float16, device)

        weights = {name: param for name, param in qlora.named_parameters() if param.requires_grad}
        self.assertEqual(weights.keys(), expected.keys())
        for name, weight in weights.items():
            self.assertEqual(weight.dtype, torch.float32)
            torch.testing.assert_close(weight.detach().cpu(), expected[name])

        packed = [layer.weight for layer in qlora.modules() if isinstance(layer, self.linear4bit)]
        self.assertTrue(packed)
        for weight in packed:
            self.assertFalse(weight.requires_grad)
            self.assertEqual(weight.dtype, torch.uint8)
            self.assertEqual(weight.quant_state.quant_type, "nf4")
            self.assertTrue(weight.quant_state.nested)
        self.assertEqual(qlora.base_model.model.model.embed_tokens.weight.dtype, torch.float16)

        qlora.train()
        loss = qlora(
            input_ids=torch.tensor([[1, 2, 3]], device=device),
            labels=torch.tensor([1], device=device),
        ).loss
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for weight in weights.values():
            self.assertIsNotNone(weight.grad)
            self.assertTrue(torch.isfinite(weight.grad).all().item())

    def test_qlora_gradient_checkpointing_enables_and_backpropagates(self):
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import LlamaConfig, LlamaForSequenceClassification

        torch = self.torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model_config = LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, num_labels=2, pad_token_id=0,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir) / "base"
            adapter_dir = Path(temp_dir) / "adapter"
            base = LlamaForSequenceClassification(model_config)
            base.save_pretrained(base_dir)
            dense = get_peft_model(base, LoraConfig(
                task_type=TaskType.SEQ_CLS, r=2, lora_alpha=4,
                target_modules=["q_proj", "v_proj"], modules_to_save=["score"],
            ))
            dense.save_pretrained(adapter_dir)
            client = self.client(0, {
                "model_name": str(base_dir),
                "lora": True,
                "gradient_checkpointing": True,
            })
            qlora = client._load_qlora_model(adapter_dir, {"dtype": torch.float16}, torch.float16, device)

        self.assertTrue(qlora.base_model.model.is_gradient_checkpointing)
        self.assertFalse(qlora.base_model.model.config.use_cache)
        self.assertEqual(qlora.base_model.model.model.embed_tokens.weight.dtype, torch.float16)

        weights = {name: param for name, param in qlora.named_parameters() if param.requires_grad}
        qlora.train()
        loss = qlora(
            input_ids=torch.tensor([[1, 2, 3]], device=device),
            labels=torch.tensor([1], device=device),
        ).loss
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for weight in weights.values():
            self.assertIsNotNone(weight.grad)
            self.assertTrue(torch.isfinite(weight.grad).all().item())

    def test_qlora_bfloat16_compute_and_embeddings(self):
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import LlamaConfig, LlamaForSequenceClassification

        torch = self.torch
        if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            self.skipTest("CUDA device does not support bfloat16.")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model_config = LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, num_labels=2, pad_token_id=0,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir) / "base"
            adapter_dir = Path(temp_dir) / "adapter"
            base = LlamaForSequenceClassification(model_config)
            base.save_pretrained(base_dir)
            dense = get_peft_model(base, LoraConfig(
                task_type=TaskType.SEQ_CLS, r=2, lora_alpha=4,
                target_modules=["q_proj", "v_proj"], modules_to_save=["score"],
            ))
            dense.save_pretrained(adapter_dir)
            client = self.client(0, {
                "model_name": str(base_dir),
                "lora": True,
                "gradient_checkpointing": True,
            })
            qlora = client._load_qlora_model(
                adapter_dir, {"dtype": torch.bfloat16}, torch.bfloat16, device
            )

        self.assertEqual(qlora.base_model.model.model.embed_tokens.weight.dtype, torch.bfloat16)
        linear4_layers = [m for m in qlora.modules() if isinstance(m, self.linear4bit)]
        self.assertTrue(linear4_layers)
        for layer in linear4_layers:
            self.assertEqual(layer.compute_dtype, torch.bfloat16)
            self.assertEqual(layer.weight.quant_state.quant_type, "nf4")
            self.assertTrue(layer.weight.quant_state.nested)

        weights = {name: param for name, param in qlora.named_parameters() if param.requires_grad}
        for weight in weights.values():
            self.assertEqual(weight.dtype, torch.float32)

        qlora.train()
        inputs = torch.tensor([[1, 2, 3]], device=device)
        labels = torch.tensor([1], device=device)
        if device.startswith("cuda"):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = qlora(input_ids=inputs, labels=labels).loss
        else:
            loss = qlora(input_ids=inputs, labels=labels).loss
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for weight in weights.values():
            self.assertIsNotNone(weight.grad)
            self.assertTrue(torch.isfinite(weight.grad).all().item())

    def test_qlora_all_linear_target_modules_bf16_grad_ckpt(self):
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import LlamaConfig, LlamaForSequenceClassification

        torch = self.torch
        if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            self.skipTest("CUDA device does not support bfloat16.")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]
        model_config = LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, num_labels=2, pad_token_id=0,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir) / "base"
            adapter_dir = Path(temp_dir) / "adapter"
            base = LlamaForSequenceClassification(model_config)
            base.save_pretrained(base_dir)
            dense = get_peft_model(base, LoraConfig(
                task_type=TaskType.SEQ_CLS, r=2, lora_alpha=4,
                target_modules=target_modules, modules_to_save=["score"],
            ))
            dense.save_pretrained(adapter_dir)
            client = self.client(0, {
                "model_name": str(base_dir),
                "lora": True,
                "gradient_checkpointing": True,
            })
            qlora = client._load_qlora_model(
                adapter_dir, {"dtype": torch.bfloat16}, torch.bfloat16, device
            )

        linear4_layers = [m for m in qlora.modules() if isinstance(m, self.linear4bit)]
        self.assertEqual(len(linear4_layers), len(target_modules))
        for layer in linear4_layers:
            self.assertEqual(layer.compute_dtype, torch.bfloat16)
            self.assertEqual(layer.weight.quant_state.quant_type, "nf4")
            self.assertTrue(layer.weight.quant_state.nested)

        weights = {name: param for name, param in qlora.named_parameters() if param.requires_grad}
        for mod in target_modules:
            self.assertTrue(any(f".{mod}.lora_A." in name for name in weights), f"Missing {mod} lora_A")
            self.assertTrue(any(f".{mod}.lora_B." in name for name in weights), f"Missing {mod} lora_B")
        for weight in weights.values():
            self.assertEqual(weight.dtype, torch.float32)

        qlora.train()
        inputs = torch.tensor([[1, 2, 3]], device=device)
        labels = torch.tensor([1], device=device)
        if device.startswith("cuda"):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = qlora(input_ids=inputs, labels=labels).loss
        else:
            loss = qlora(input_ids=inputs, labels=labels).loss
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for weight in weights.values():
            self.assertIsNotNone(weight.grad)
            self.assertTrue(torch.isfinite(weight.grad).all().item())
