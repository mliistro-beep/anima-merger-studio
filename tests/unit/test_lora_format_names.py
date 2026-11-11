"""The keys of a module in each LoRA format, from its target alone."""

from anima_merger.core.arch import GENERATIONS, build_profile, build_text_encoder_profile
from anima_merger.core.lora_format.names import kohya_key_names, peft_key_names


def test_kohya_names_of_a_dit_and_a_text_encoder_module() -> None:
    dit = build_profile(GENERATIONS[28]).lora_targets["blocks.3.mlp.layer1"]
    keys = kohya_key_names(dit)
    assert keys.down == "lora_unet_blocks_3_mlp_layer1.lora_down.weight"
    assert keys.up == "lora_unet_blocks_3_mlp_layer1.lora_up.weight"
    assert keys.alpha == "lora_unet_blocks_3_mlp_layer1.alpha"
    te = build_text_encoder_profile().lora_targets["model.layers.0.mlp.down_proj"]
    assert kohya_key_names(te).down == "lora_te_layers_0_mlp_down_proj.lora_down.weight"


def test_peft_names_have_no_alpha() -> None:
    dit = build_profile(GENERATIONS[28]).lora_targets["blocks.3.mlp.layer1"]
    keys = peft_key_names(dit)
    assert keys.down == "diffusion_model.blocks.3.mlp.layer1.lora_A.weight"
    assert keys.up == "diffusion_model.blocks.3.mlp.layer1.lora_B.weight"
    assert keys.alpha is None
