from omegaconf import OmegaConf

def round_to_multiple(value: int, numerator: int, denominator: int, multiple: int) -> int:
    """Return value * numerator/denominator, rounded to the nearest multiple of `multiple`."""
    return round(value * (numerator/denominator) / multiple) * multiple

OmegaConf.register_new_resolver("round_to_multiple", round_to_multiple)