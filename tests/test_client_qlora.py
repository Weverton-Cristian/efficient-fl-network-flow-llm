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
