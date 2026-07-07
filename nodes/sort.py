import torch

from ..utils.mask_ops import (
    mask_to_bhw,
    reference_points,
    sort_indices,
    debug_image,
)


class MaskSortByPosition:
    """Sort a list of masks by spatial position (centroid or extreme point)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK",),
                "reference_point": (["centroid", "extreme_point"],),
                "sort_left_to_right": ("BOOLEAN", {"default": True}),
                "sort_top_to_bottom": ("BOOLEAN", {"default": True}),
                "primary_axis_horizontal": ("BOOLEAN", {"default": True}),
                "flatten_before_sort": ("BOOLEAN", {"default": False}),
                "drop_below_threshold": ("BOOLEAN", {"default": False}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("masks", "debug_image")
    OUTPUT_IS_LIST = (True, False)
    FUNCTION = "sort_masks"
    CATEGORY = "MultiMaskOps"

    def sort_masks(self, masks, reference_point, sort_left_to_right,
                   sort_top_to_bottom, primary_axis_horizontal,
                   flatten_before_sort, drop_below_threshold, threshold):
        # INPUT_IS_LIST: widgets arrive as single-item lists; collapse them.
        reference_point = reference_point[0]
        sort_left_to_right = sort_left_to_right[0]
        sort_top_to_bottom = sort_top_to_bottom[0]
        primary_axis_horizontal = primary_axis_horizontal[0]
        flatten_before_sort = flatten_before_sort[0]
        drop_below_threshold = drop_below_threshold[0]
        threshold = threshold[0]

        # Normalize incoming masks to individual [1, H, W], preserving originals.
        flat = []
        for m in masks:
            m = mask_to_bhw(m)
            for j in range(m.shape[0]):
                flat.append(m[j:j + 1])
        batch = torch.cat(flat, dim=0)  # [N, H, W] - ORIGINAL, unmodified

        H, W = batch.shape[-2:]

        # Preprocessing happens inside reference_points and affects ONLY sorting.
        pts = reference_points(
            batch, primary_axis_horizontal,
            sort_left_to_right, sort_top_to_bottom, reference_point,
            threshold=threshold,
            flatten_before_sort=flatten_before_sort,
            drop_below_threshold=drop_below_threshold,
        )
        order = sort_indices(
            pts, primary_axis_horizontal,
            sort_left_to_right, sort_top_to_bottom
        )

        # Return ORIGINAL masks, just reordered.
        sorted_masks = [batch[i:i + 1] for i in order]
        sorted_pts = [pts[i] for i in order]

        dbg = debug_image(sorted_pts, H, W, radius=10)

        return (sorted_masks, dbg)


NODE_CLASS_MAPPINGS = {
    "MaskSortByPosition": MaskSortByPosition,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskSortByPosition": "Mask Sort By Position",
}