def extract_required_kwargs(full_kwargs : dict, req_keys: list[str]):
    return {k : v for k, v in full_kwargs.items() if k in req_keys}