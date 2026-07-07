from ..utils.mask_ops import mask_to_bhw


class MaskPickByIndex:
    """Return a single mask from a list by index.

    Supports Python-style negative indexing (-1 = last mask, -2 = second to
    last, ...). Out-of-range indices are clamped to the nearest valid mask on
    both ends, so the node always returns a valid mask given a non-empty list.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK", {"tooltip": "A list of masks to pick from."}),
                "index": ("INT", {"default": 0, "min": -10000, "max": 10000, "step": 1, "tooltip": "Which mask to return. 0 = first, 1 = second, ... Negative counts from the end (-1 = last). Out-of-range values clamp to the nearest end."}),
            }
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "pick"
    CATEGORY = "MultiMaskOps"

    def pick(self, masks, index):
        # INPUT_IS_LIST: 'index' arrives as a single-item list.
        index = index[0]

        # Flatten any batched entries into individual [1, H, W] masks.
        flat = []
        for m in masks:
            m = mask_to_bhw(m)
            for j in range(m.shape[0]):
                flat.append(m[j:j + 1])

        n = len(flat)
        if n == 0:
            raise ValueError("MaskPickByIndex received an empty mask list.")

        # Negative index counts from the end.
        resolved = index + n if index < 0 else index
        # Clamp to a valid position on both ends.
        resolved = max(0, min(resolved, n - 1))

        return (flat[resolved],)


NODE_CLASS_MAPPINGS = {
    "MaskPickByIndex": MaskPickByIndex,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskPickByIndex": "Mask Pick By Index",
}