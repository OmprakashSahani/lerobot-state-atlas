"""Check both PI05 checkpoints against the runtime module without loading weights.

Reads only SafeTensors headers (HTTP range requests) and builds the policy on
CPU without loading any weights, then applies the runner's key-mapping rules and prints
missing, unexpected and shape-mismatched tensors. Runs on a CPU job.
"""

import json

from huggingface_hub import get_safetensors_metadata, hf_hub_download

from lerobot_state_atlas.checkpoint_comparison.checkpoints import (
    BASE_UNUSED_EXPERT_HEAD,
    _base_target_key,
)
from lerobot_state_atlas.checkpoint_comparison.compatibility import (
    adapt_pi05_finetuned_config,
)
from lerobot_state_atlas.checkpoint_comparison.pi05_factory import (
    _default_constructor,
    _thaw,
)

FT, FT_REV = (
    "DreamMachines/actuator_unboxing_4h_diverse_fullft_bs256",
    "6c50dbbccd576e4e384ed51a8244272aab5f3c62",
)
BASE, BASE_REV = "lerobot/pi05_base", "b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba"

source = json.loads(open(hf_hub_download(FT, "config.json", revision=FT_REV)).read())
result = adapt_pi05_finetuned_config(
    source,
    "0.6.0",
    {
        "device": "cpu",
        "dtype": "bfloat16",
        "compile_model": False,
        "gradient_checkpointing": False,
    },
)
config = _thaw(result.effective_config)
config.update(compile_model=False, gradient_checkpointing=False, device="cpu")
# LeRobot moves the model to config.device inside the constructor, so the
# meta device cannot be used; a 32 GB CPU machine builds it with random init.
policy = _default_constructor(config)
expected = {key: tuple(value.shape) for key, value in policy.state_dict().items()}
print(
    "module tensors", len(expected), "drop_unused_lm_head", result.drop_unused_lm_head
)

for repo, revision, kind in ((BASE, BASE_REV, "base"), (FT, FT_REV, "fine-tuned")):
    meta = get_safetensors_metadata(repo, revision=revision)
    tensors, header = {}, {}
    for file_meta in meta.files_metadata.values():
        header.update(file_meta.metadata or {})
        for name, info in file_meta.tensors.items():
            tensors[name] = tuple(info.shape)
    mapped, unexpected, mismatched = set(), [], []
    for key, shape in sorted(tensors.items()):
        if kind == "fine-tuned":
            target = key if key.startswith("model.") else None
        elif key == BASE_UNUSED_EXPERT_HEAD and f"model.{key}" not in expected:
            if result.drop_unused_lm_head:
                continue
            target = f"model.{key}"
        else:
            target, _ = _base_target_key(key, set(expected), header, {})
        if target is None or target not in expected:
            unexpected.append(key)
        elif expected[target] != shape:
            mismatched.append(f"{key}: {shape} vs {expected[target]}")
        else:
            mapped.add(target)
    missing = sorted(set(expected) - mapped)
    print(
        f"== {kind}: tensors {len(tensors)} mapped {len(mapped)} "
        f"missing {len(missing)} unexpected {len(unexpected)} mismatched {len(mismatched)}"
    )
    for label, items in (
        ("missing", missing),
        ("unexpected", unexpected),
        ("mismatched", mismatched),
    ):
        for item in items[:25]:
            print(f"  {label}: {item}")
groups: dict[int, list[str]] = {}
for name, parameter in policy.named_parameters(remove_duplicate=False):
    groups.setdefault(id(parameter), []).append(name)
for name in (
    "model.paligemma_with_expert.paligemma.lm_head.weight",
    "model.paligemma_with_expert.gemma_expert.lm_head.weight",
):
    aliases = next((g for g in groups.values() if name in g), [name])
    print("aliases of", name, "->", aliases)
print("KEYCHECK DONE")
