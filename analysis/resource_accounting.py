import sys
from pathlib import Path
from dataclasses import dataclass, field

import matplotlib.pyplot as plt

module_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(module_dir / "src"))

from transformer_lm import TransformerLM

@dataclass
class ModelConfig:
    name: str
    vocab_size: int
    context_length: int
    num_layers: int
    d_model: int
    num_heads: int
    d_ff: int = field(init=False)

    def __post_init__(self):
        self.d_ff = round((8 * self.d_model // 3) / 64) * 64

precision_to_bytes_map = {
    "FP32": 4,
    "FP16": 2,
    "BF16": 2
}

def plot_flops_breakdown(results: dict[str, dict[str, int]]):
    """results maps model name -> your FLOPs dict (including 'total')."""
    models = list(results)
    components = [k for k in results[models[0]] if k != "total"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = [0.0] * len(models)

    for comp in components:
        pct = [100 * results[m][comp] / results[m]["total"] for m in models]
        bars = ax.bar(models, pct, bottom=bottom, label=comp)
        # label only segments tall enough to hold text
        ax.bar_label(bars, labels=[f"{p:.1f}%" if p >= 4 else "" for p in pct],
                     label_type="center")
        bottom = [b + p for b, p in zip(bottom, pct)]

    ax.set_ylabel("Share of total FLOPs (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    return fig

def format_params(n: int) -> str:
    units = ["", "K", "M", "B", "T"]
    value = float(n)
    i = 0
    # 999.95 so that 999,999 becomes "1M" rather than "1000K"
    while abs(value) >= 999.95 and i < len(units) - 1:
        value /= 1000
        i += 1
    number = f"{value:.1f}".removesuffix(".0")
    return number + units[i]

def format_flops(n: int) -> str:
    mantissa, exponent = f"{n:.2e}".split("e")
    return f"{mantissa} × 10^{int(exponent)}"

def format_memory(num_bytes: int, binary: bool = True) -> str:
    base = 1024 if binary else 1000
    units = ["B", "KiB", "MiB", "GiB", "TiB"] if binary else ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    i = 0
    # move up a unit before rounding would print e.g. "1024.00 MiB"
    while abs(value) >= base - 0.005 and i < len(units) - 1:
        value /= base
        i += 1
    number = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{number} {units[i]}"

def get_parameter_count(model: ModelConfig):
    "2VD +  4ND^2 + 2ND + 3NDF + D"

    param_count = {
        "embed": 2 * model.vocab_size * model.d_model,
        "attn": 4 * model.num_layers * model.d_model ** 2,
        "ffn": 3 * model.num_layers * model.d_model * model.d_ff,
        "trans_rms_norm": 2 * model.num_layers * model.d_model,
        "output_norm": model.d_model
    }

    param_count["total"] = sum(param_count.values())

    return param_count

def get_param_memory_estimate(model: ModelConfig, precision: str):
    param_count = get_parameter_count(model)['total']

    return precision_to_bytes_map[precision] * param_count

def get_forward_pass_flops_estimate(model: ModelConfig):
    "4NL^2D + 8ND^2L + 6NFDL + 2VDL"

    flops_estimate = {
        "q_k_v_o_projections": 8 * model.num_layers * (model.d_model ** 2) * model.context_length,
        "scaled_dot_prod_attn": 4 * model.num_layers * model.context_length ** 2 * model.d_model,
        "feed_foward": 6 * model.num_layers * model.d_ff * model.d_model * model.context_length,
        "output_embed_proj": 2 * model.vocab_size * model.d_model * model.context_length
    }

    flops_estimate['total'] = sum(flops_estimate.values())

    return flops_estimate

def cross_check_param_count(model: ModelConfig):
    est_param_count = get_parameter_count(model)

    lm = TransformerLM(
        model.d_model,
        model.num_heads,
        model.d_ff,
        model.vocab_size,
        model.context_length,
        model.num_layers
    )
    actual_params_count = sum([p.numel() for p in lm.parameters() if p.requires_grad])

    assert actual_params_count == est_param_count['total']

if __name__ == '__main__':
    output_path = module_dir / "assets"
    gpt2_small = ModelConfig(
        name = "gpt2_small",
        vocab_size = 50_257,
        context_length = 1024,
        num_layers = 12,
        d_model = 768,
        num_heads = 12,
    )

    gpt2_medium = ModelConfig(
        name = "gpt2_medium",
        vocab_size = 50_257,
        context_length = 1024,
        num_layers = 24,
        d_model = 1024,
        num_heads = 16,
    )

    gpt2_large = ModelConfig(
        name = "gpt2_large",
        vocab_size = 50_257,
        context_length = 1024,
        num_layers = 36,
        d_model = 1280,
        num_heads = 20,
    )

    gpt2_xl = ModelConfig(
        name = "gpt2_xl",
        vocab_size = 50_257,
        context_length = 1024,
        num_layers = 48,
        d_model = 1600,
        num_heads = 25,
    )

    gpt2_xl_with_long_context = ModelConfig(
        name = "gpt2_xl\n(long_context)",
        vocab_size = 50_257,
        context_length = 16_384,
        num_layers = 48,
        d_model = 1600,
        num_heads = 25,
    )

    flops_estimates = {}
    for model in [gpt2_small, gpt2_medium, gpt2_large, gpt2_xl, gpt2_xl_with_long_context]:
        print(model.name)
        print("Params:", format_params(get_parameter_count(model)['total']))
        print("Params Memory: ", format_memory(get_param_memory_estimate(model, precision="FP32")))
        flops_estimate = get_forward_pass_flops_estimate(model)

        print("FLOPs Estimate:")
        for key, val in flops_estimate.items():
            print("\t", key, ":", format_flops(val))
        flops_estimates[model.name] = flops_estimate

    plot_flops_breakdown(flops_estimates).savefig(output_path / "flops_breakdown.png")

    cross_check_param_count(gpt2_xl_with_long_context)