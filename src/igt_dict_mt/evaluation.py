"""Batched generation with NLLB, independent of the Trainer's eval loop.

One function produces every hypothesis in the project (per-epoch validation,
test checkpoints and final scores), so all numbers come from identical
decoding settings.

Embedding conditions (:mod:`igt_dict_mt.features`) pass ``features``: per source, the feature ids of its tokens.
The encoder is then run once with them and ``generate`` receives its outputs.
"""

from __future__ import annotations

from typing import Sequence


def generate(
    model,
    tokenizer,
    sources: Sequence[str],
    *,
    src_lang: str,
    tgt_lang: str,
    batch_size: int = 16,
    num_beams: int = 1,
    max_new_tokens: int = 256,
    max_source_length: int = 256,
    precision: str = "fp32",
    features: Sequence[tuple[list[int], list[list[int]]]] | None = None,
) -> list[str]:
    import torch

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    tokenizer.src_lang = src_lang
    forced_bos = tokenizer.convert_tokens_to_ids(tgt_lang)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    use_amp = dtype is not None and device.type == "cuda"
    wrapper = None
    if features is not None:
        from .features import find_wrapper, pad_features

        wrapper = find_wrapper(model)
        if wrapper is None or len(features) != len(sources):
            raise ValueError("features given, but the model has no feature wrapper or the counts differ")

    # Longest first: fewer padding tokens and early OOM if a batch is too big.
    order = sorted(range(len(sources)), key=lambda i: len(sources[i]), reverse=True)
    outputs: list[str] = [""] * len(sources)
    try:
        with torch.no_grad():
            for start in range(0, len(order), batch_size):
                idx = order[start : start + batch_size]
                enc = tokenizer(
                    [sources[i] for i in idx],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_source_length,
                ).to(device)
                extra = {}
                with torch.autocast(device_type=device.type, dtype=dtype or torch.float32, enabled=use_amp):
                    if wrapper is not None:
                        lengths = enc["attention_mask"].sum(1).tolist()
                        if any(len(features[i][0]) != n for i, n in zip(idx, lengths)):
                            raise ValueError("feature positions do not match the tokenized sources")
                        padded = pad_features([features[i][0] for i in idx], [features[i][1] for i in idx],
                                              enc["input_ids"].shape[1], len(features[idx[0]][1][0]) if features[idx[0]][1] else 1)
                        padded = {k: v.to(device) for k, v in padded.items()}
                        with wrapper.using(padded["feat_ids"], padded["atom_ids"]):
                            extra["encoder_outputs"] = model.get_encoder()(
                                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], return_dict=True)
                    generated = model.generate(
                        **enc,
                        **extra,
                        forced_bos_token_id=forced_bos,
                        num_beams=num_beams,
                        max_new_tokens=max_new_tokens,
                    )
                texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
                for i, text in zip(idx, texts):
                    outputs[i] = text.strip()
    finally:
        if was_training:
            model.train()
    return outputs
