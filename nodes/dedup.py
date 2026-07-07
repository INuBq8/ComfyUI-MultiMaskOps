import torch

from ..utils.mask_ops import (
    mask_to_bhw,
    group_by_iou,
    mask_union,
    mask_intersection,
    colored_group_image,
    distinct_colors,
)


class MaskDeduplicate:
    """Detect and remove duplicate masks from a list using transitive IoU
    grouping. Each group of near-identical masks is collapsed into a single
    mask according to the chosen keep mode."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK", {"tooltip": "A list of masks to deduplicate."}),
                "iou_threshold": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Minimum Intersection-over-Union for two masks to count as duplicates. Grouping is transitive: if A~B and B~C, all three merge. Higher = stricter (only near-identical masks merge)."}),
                "keep": (["largest", "smallest", "first", "AND", "OR"], {"tooltip": "How to collapse each duplicate group. largest/smallest/first pick one existing mask; OR = union of the group (max); AND = intersection of the group (min)."}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Binarization cutoff for computing IoU and mask areas. Pixels >= threshold count as 'on'. Does not affect AND/OR output values."}),
            }
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("MASK", "INT", "IMAGE")
    RETURN_NAMES = ("masks", "removed_count", "group_images")
    OUTPUT_TOOLTIPS = ("The deduplicated masks, one per duplicate group.",
                       "How many masks were removed as duplicates.",
                       "One image per duplicate group, each mask in a distinct color (overlaps blend). Only groups with 2+ members are shown.")
    OUTPUT_IS_LIST = (True, False, True)
    FUNCTION = "deduplicate"
    CATEGORY = "MultiMaskOps"

    def deduplicate(self, masks, iou_threshold, keep, threshold):
        # INPUT_IS_LIST: collapse widget lists to scalars.
        iou_threshold = iou_threshold[0]
        keep = keep[0]
        threshold = threshold[0]

        # Flatten to individual [1, H, W] masks (originals preserved).
        flat = []
        for m in masks:
            m = mask_to_bhw(m)
            for j in range(m.shape[0]):
                flat.append(m[j:j + 1])

        if len(flat) == 0:
            raise ValueError("MaskDeduplicate received an empty mask list.")

        batch = torch.cat(flat, dim=0)  # [N, H, W]
        n = batch.shape[0]

        # Transitive IoU grouping (connected components).
        groups = group_by_iou(batch, iou_threshold, binarize_threshold=threshold)

        result_masks = []
        group_images = []

        for group in groups:
            group_masks = [batch[i] for i in group]  # list of [H, W]

            # Collapse the group to a single survivor per keep mode.
            if keep == "first":
                survivor = batch[group[0]]
            elif keep == "largest":
                areas = [(batch[i] > threshold).sum().item() for i in group]
                survivor = batch[group[int(torch.tensor(areas).argmax())]]
            elif keep == "smallest":
                areas = [(batch[i] > threshold).sum().item() for i in group]
                survivor = batch[group[int(torch.tensor(areas).argmin())]]
            elif keep == "OR":
                survivor = mask_union(group_masks)
            elif keep == "AND":
                survivor = mask_intersection(group_masks)
            else:
                survivor = batch[group[0]]

            result_masks.append(survivor.unsqueeze(0))  # [1, H, W]

            # Debug image only for groups that actually had duplicates (2+).
            if len(group) >= 2:
                colors = distinct_colors(len(group))
                group_images.append(colored_group_image(group_masks, colors))

        removed_count = n - len(groups)

        # If no duplicate groups existed, emit a single blank image so the
        # IMAGE output is never an empty list (which some nodes dislike).
        if len(group_images) == 0:
            H, W = batch.shape[-2:]
            group_images.append(torch.ones(1, H, W, 3))

        return (result_masks, removed_count, group_images)


NODE_CLASS_MAPPINGS = {
    "MaskDeduplicate": MaskDeduplicate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskDeduplicate": "Mask Deduplicate",
}