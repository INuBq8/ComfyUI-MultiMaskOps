import torch

from ..utils.mask_ops import (
    mask_to_bhw,
    binarize,
    dilate_batch,
    feather,
    subtract,
)


class MaskExpandWithoutOverlap:
    """Expand (and optionally feather) each mask in a list while preventing it
    from leaking into other masks' regions.

    overlap_policy controls what is protected and how contested empty space is
    handled:
      - allow    : subtract only others' ORIGINAL regions; expansions may
                   overlap freely in empty space (values kept).
      - retreat  : subtract others' EXPANDED regions; contested pixels cleared
                   in both masks (clean empty seam).
      - priority : like retreat, but earlier-in-list masks win contested
                   pixels (gap-free, deterministic by order).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK", {"tooltip": "A list of masks to expand/feather while preventing overlap."}),
                "expand_pixels": ("INT", {"default": 10, "min": 0, "max": 4096, "step": 1, "tooltip": "Pixels to grow each mask (native GrowMask method). 0 = no expansion."}),
                "tapered_corners": ("BOOLEAN", {"default": True, "tooltip": "Rounds the corners of the expansion (matches native GrowMask). True = rounded growth, False = square growth."}),
                "feather_amount": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 1, "tooltip": "Gaussian blur radius for soft edges (used as sigma, matches KJNodes GrowMaskWithBlur). 0 = no feather."}),
                "feather_mode": (["cut_feather", "preserve_feather"], {"tooltip": "How feathering interacts with neighbors. cut_feather = feather then subtract neighbors (hard seam at neighbor edge). preserve_feather = subtract, feather, subtract again (soft seam that never leaks into neighbors)."}),
                "overlap_policy": (["allow", "retreat", "priority"], {"tooltip": "How expansions interact. allow = may overlap freely in empty space (only original regions protected). retreat = contested empty pixels cleared in both masks (clean seam). priority = earlier masks in the list win contested pixels (gap-free)."}),
                "subtract_hard": ("BOOLEAN", {"default": True, "tooltip": "Flatten the protected/subtracted region so masks can never leave any nonzero value inside another mask's area. Recommended on."}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Binarization cutoff used when building the hard protection regions."}),
            }
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("masks",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "expand"
    CATEGORY = "MultiMaskOps"

    def expand(self, masks, expand_pixels, tapered_corners, feather_amount, feather_mode,
               overlap_policy, subtract_hard, threshold):
        expand_pixels = expand_pixels[0]
        tapered_corners = tapered_corners[0]
        feather_amount = feather_amount[0]
        feather_mode = feather_mode[0]
        overlap_policy = overlap_policy[0]
        subtract_hard = subtract_hard[0]
        threshold = threshold[0]

        # Flatten to a single [N, H, W] batch.
        flat = []
        for m in masks:
            m = mask_to_bhw(m)
            for j in range(m.shape[0]):
                flat.append(m[j])
        n = len(flat)
        if n == 0:
            raise ValueError("MaskExpandWithoutOverlap received an empty mask list.")

        batch = torch.stack(flat, dim=0)  # [N, H, W] originals

        # --- Precompute shared quantities ONCE (this is the speed win) ---
        # Hard originals and their cumulative union.
        orig_hard = binarize(batch, threshold) if subtract_hard else batch  # [N,H,W]
        total_orig_union = orig_hard.max(dim=0).values  # [H, W] union of all originals

        # Expanded masks: one batched separable dilation for the whole stack.
        expanded = dilate_batch(batch, expand_pixels, tapered_corners)          # [N, H, W] soft
        expanded_hard = binarize(expanded, threshold)           # [N, H, W]
        total_exp_union = expanded_hard.max(dim=0).values       # [H, W]

        results = []
        for i in range(n):
            self_orig_hard = orig_hard[i]

            # "others original" = union of all originals minus this one's.
            # Since union is max, removing self where self is the only contributor
            # requires care; simplest correct form: max over others.
            if n == 1:
                others_original = torch.zeros_like(self_orig_hard)
                others_expanded = torch.zeros_like(self_orig_hard)
            else:
                others_original = _union_excluding(orig_hard, i)
                if overlap_policy == "allow":
                    others_expanded = others_original  # unused, kept defined
                elif overlap_policy == "retreat":
                    others_expanded = _union_excluding(expanded_hard, i)
                else:  # priority: only earlier masks protect their expansion
                    if i == 0:
                        others_expanded = torch.zeros_like(self_orig_hard)
                    else:
                        earlier_exp = expanded_hard[:i].max(dim=0).values
                        earlier_orig = orig_hard[:i].max(dim=0).values
                        others_expanded = torch.maximum(earlier_exp, earlier_orig)

            # Region to subtract during processing.
            if overlap_policy == "allow":
                region = others_original
            else:
                region = others_expanded

            grown = expanded[i]  # already dilated

            if feather_amount > 0:
                if feather_mode == "cut_feather":
                    soft = feather(grown, feather_amount)
                    final = subtract(soft, region)
                else:  # preserve_feather
                    cut = subtract(grown, region)
                    soft = feather(cut, feather_amount)
                    final = subtract(soft, region)
            else:
                final = subtract(grown, region)

            # INVARIANT: never leak into any other mask's ORIGINAL area.
            if n > 1:
                final = subtract(final, others_original)

            results.append(final.unsqueeze(0))

        return (results,)


def _union_excluding(stack_nhw, i):
    """Max-union of all slices except index i, without rebuilding lists."""
    n = stack_nhw.shape[0]
    if n == 1:
        return torch.zeros_like(stack_nhw[0])
    if i == 0:
        return stack_nhw[1:].max(dim=0).values
    if i == n - 1:
        return stack_nhw[:-1].max(dim=0).values
    top = stack_nhw[:i].max(dim=0).values
    bot = stack_nhw[i + 1:].max(dim=0).values
    return torch.maximum(top, bot)


NODE_CLASS_MAPPINGS = {
    "MaskExpandWithoutOverlap": MaskExpandWithoutOverlap,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskExpandWithoutOverlap": "Mask Expand Without Overlap",
}