"""Single-request decode projections for the released Llama DCQ exports."""

import json
from pathlib import Path

import torch

from .extension import get_grouped13, get_silu_down
from .pair_prefill_model import packed_pairs


def _install_mlp8(mlp, extension):
    original = mlp.forward
    down = mlp.down_proj
    args = (down.strict_weight, down.scale_data, down.lookup, down.sign_input, down.sign_output,
            down.B_L, down.B_R, down.outs, down.blocks)

    def forward(x):
        if x.shape != (1, 1, 4096):
            return original(x)
        gate, up = mlp._g_projection(x)
        return extension.run_silu(gate.view(1, 14336), up.view(1, 14336), *args).view_as(x)

    mlp.forward = forward


def _group(layers, choice, gate=False):
    engine, splits = (int(s[1:]) for s in choice.split("_"))
    tables = [packed_pairs(layer.lookup) for layer in layers]
    return get_grouped13().Group(
        [layer.packed_weight for layer in layers], [layer.scale_data for layer in layers],
        tables, [layer.sign_input for layer in layers], [layer.sign_output for layer in layers],
        layers[0].B_R, layers[0].B_L, splits, engine, gate,
    )


def _install_block13(block, choices):
    attn, mlp = block.self_attn, block.mlp
    projections = (attn.q_proj, attn.k_proj, attn.v_proj)
    qkv = _group(projections, choices["qkv"])
    gateup = _group((mlp.gate_proj, mlp.up_proj), choices["gateup"], gate=True)
    down = _group((mlp.down_proj,), choices["down"])
    old_down, old_mlp = mlp.down_proj.forward, mlp.forward

    def project(x):
        if x.shape[:2] == (1, 1):
            return qkv.forward(x).unbind(0)
        return tuple(layer(x) for layer in projections)

    def gated(x):
        if x.shape[:2] != (1, 1):
            return old_mlp(x)
        return mlp.down_proj(gateup.forward(x).view(1, 1, -1))

    def project_down(x):
        if x.shape[:2] != (1, 1):
            return old_down(x)
        return down.forward(x).view(1, 1, -1)

    attn._g_projection = project
    attn._dcq_group = qkv
    mlp.down_proj.forward = project_down
    mlp.forward = gated

    # The archived output projection uses four split-K partitions, 16 LUT
    # replicas and 256 threads. Scratch belongs to the serial Engine instance.
    layer = attn.o_proj
    assert choices["out"] == "previous" and layer.B_L == 1024
    original = layer.forward
    options = dict(device=layer.lookup.device, dtype=torch.float16)
    transformed = torch.empty((1, layer.in_features), **options)
    result = torch.empty((1, layer.out_features), **options)
    parts = torch.empty((4, layer.out_features), device=result.device, dtype=torch.float32)

    def project_output(x):
        if x.shape[:2] != (1, 1):
            return original(x)
        layer.ext.fwht(x.view(1, -1), layer.sign_input, transformed, layer.B_R, True)
        layer.ext.native(transformed, layer.packed_weight, layer.scale_data, layer.lookup, parts, 16 | 64)
        layer.ext.post(parts, layer.sign_output, result, layer.B_L)
        return result.view_as(x)

    layer.forward = project_output


def install_decode(model, model_name):
    """Return the fast-path model ID for compatible exports; otherwise keep the existing operators."""
    layers = model.model.layers
    if model.config.hidden_act != "silu":
        return None
    if model_name == "llama3_8b":
        if not all(b.mlp.down_proj.mode == "rowwise" and b.mlp.down_proj.B_R == 2048
                   and b.mlp.down_proj.in_features == 14336 and b.mlp.down_proj.bias is None
                   and hasattr(b.mlp, "_g_projection") and hasattr(b.self_attn, "_g_projection") for b in layers):
            return None
        ext = get_silu_down()
        for block in layers:
            _install_mlp8(block.mlp, ext)
    elif model_name == "llama2_13b":
        for block in layers:
            for layer in (block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj,
                          block.self_attn.o_proj, block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj):
                sizes = {5120: 1024, 13824: 512}
                if (layer.mode != "joint" or layer.bias is not None
                        or sizes.get(layer.in_features) != layer.B_R or sizes.get(layer.out_features) != layer.B_L):
                    return None
        choices = json.loads((Path(__file__).parent / "grouped13" / "choices.json").read_text())
        for block in layers:
            _install_block13(block, choices)
    else:
        return None
    return model_name
