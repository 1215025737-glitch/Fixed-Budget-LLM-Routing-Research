def apply_feature_family(family, text, length):
    if family == "text":
        return text
    if text.keys() != length.keys():
        raise ValueError("Feature sample IDs differ")
    if family == "length":
        return length
    if family == "blend":
        return {sid: [(a + b) / 2 for a, b in zip(text[sid], length[sid], strict=True)] for sid in text}
    raise ValueError(f"Unknown feature family: {family}")

