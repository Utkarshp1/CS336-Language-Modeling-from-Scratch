from omegaconf import OmegaConf

from .general import PROJECT_ROOT

def round_to_multiple(value: int, numerator: int, denominator: int, multiple: int) -> int:
    """Return value * numerator/denominator, rounded to the nearest multiple of `multiple`."""
    return round(value * (numerator/denominator) / multiple) * multiple

def get_project_root() -> str:
    return PROJECT_ROOT

def human_readable_count(n: int) -> str:
    """10_000 -> '10k', 32_000 -> '32k', 1_000_000 -> '1M'.

    Counts that aren't an exact multiple of 1k fall back to the plain number,
    so 32_768 stays '32768' rather than a rounded label that could be
    confused with 32_800.
    """
    n = int(n)
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1_000 and n % 1_000 == 0:
        return f"{n // 1_000}k"
    return str(n)

OmegaConf.register_new_resolver("round_to_multiple", round_to_multiple)
OmegaConf.register_new_resolver("project_root", get_project_root)
OmegaConf.register_new_resolver("human_count", human_readable_count)