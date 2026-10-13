"""A tiny random Qwen2.5-VL (model + processor) that runs on CPU with no download. Test fixture only."""
import torch

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
WORDS = ["yes", "Yes", "no", "No", "A", "B", "C", "D", "E", "F", "system", "user", "assistant", "is", "there", "a", "the", "of", "what",
         "organ", "shown", "liver", "lung", "heart", "kidney", "fracture", "normal", "answer", "with", "single", "word", "or", "short",
         "phrase", "options", "letter", "correct", "option", "only", "how", "confident", "are", "you", "that", "your", "reply", "number",
         "from", "0", "to", "100", "unknown", "mri", "ct", "xray", "chest", "brain", "left", "right", "image", "this", "in"]

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{% if m['content'] is string %}{{ m['content'] }}{% else %}"
    "{% for c in m['content'] %}{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% elif c['type'] == 'text' %}{{ c['text'] }}{% endif %}{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def make_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {t: i for i, t in enumerate(SPECIALS + ["<unk>"] + WORDS)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>")); tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": SPECIALS[1:]})
    return tok


def make_tiny(seed=0):
    from transformers import (Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor, Qwen2VLImageProcessor, Qwen2VLVideoProcessor)
    tok = make_tokenizer(); ids = {t: tok.convert_tokens_to_ids(t) for t in SPECIALS}
    cfg = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=512, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
                         tie_word_embeddings=False),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=14, spatial_merge_size=2,
                           temporal_patch_size=2, fullatt_block_indexes=[1], window_size=56),
        image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"], vision_start_token_id=ids["<|vision_start|>"],
        vision_end_token_id=ids["<|vision_end|>"])
    torch.manual_seed(seed)
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    model.generation_config.pad_token_id = ids["<|endoftext|>"]
    model.generation_config.eos_token_id = ids["<|im_end|>"]
    proc = Qwen2_5_VLProcessor(image_processor=Qwen2VLImageProcessor(min_pixels=16 * 28 * 28, max_pixels=16 * 28 * 28), tokenizer=tok, video_processor=Qwen2VLVideoProcessor(),
                               chat_template=CHAT_TEMPLATE)
    return model, proc


if __name__ == "__main__":
    from PIL import Image
    m, p = make_tiny()
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "is there a fracture"}]}]
    text = p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); print(repr(text))
    enc = p(text=[text], images=[Image.new("RGB", (64, 64), "gray")], return_tensors="pt"); print({k: v.shape for k, v in enc.items()})
    out = m.generate(**enc, max_new_tokens=4, do_sample=False); print(out.shape)
