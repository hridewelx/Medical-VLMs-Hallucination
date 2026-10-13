"""E0's Runner plus a saved PEFT adapter. The stock-model path in e0/model.py is untouched. Needs torch + GPU (or a CPU test model)."""
from __future__ import annotations

from pathlib import Path

from e0.model import Runner


class AdapterRunner(Runner):
    def __init__(self, cfg, img_paths, adapter_dir):
        super().__init__(cfg, img_paths)
        self.adapter_dir = Path(adapter_dir)

    def load(self):
        super().load()                  # same base-model load, dtype choice, EOS ids, answer-token check as E0
        return self.attach_adapter()

    def attach_adapter(self):
        """Unmerged PeftModel, the same way the pilot's cmd_eval loads an adapter."""
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(self.model, Path(self.adapter_dir))
        self.model.eval()
        lora = {n: p for n, p in self.model.named_parameters() if "lora_" in n}
        assert lora, "adapter loaded but no LoRA parameters found"
        b_norm = sum(float(p.detach().float().abs().sum()) for n, p in lora.items() if "lora_B" in n)
        assert b_norm > 0, "all lora_B weights are zero: this adapter is untrained or did not load, so it equals the stock model"
        print(f"adapter {self.adapter_dir} attached | LoRA tensors {len(lora)} | active {self.model.active_adapters}")
        return self
