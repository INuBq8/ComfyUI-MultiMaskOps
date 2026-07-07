import torch


class MaskBatchToList:
    """Convert a mask batch [N, H, W] into a list of N individual [1, H, W] masks."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK", {"tooltip": "A mask batch [N, H, W]. Output is a list of N individual masks, one per downstream execution."}),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("masks",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "batch_to_list"
    CATEGORY = "MultiMaskOps"

    def batch_to_list(self, masks):
        if masks.dim() == 2:
            masks = masks.unsqueeze(0)  # [H, W] -> [1, H, W]

        mask_list = [masks[i:i + 1] for i in range(masks.shape[0])]
        return (mask_list,)


class MaskListToBatch:
    """Convert a list of masks into a single batch tensor [N, H, W]."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK", {"tooltip": "A list of masks. Output is a single batch tensor [N, H, W]. Masks of differing sizes are resized to match the first."}),
            }
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("masks",)
    FUNCTION = "list_to_batch"
    CATEGORY = "MultiMaskOps"

    def list_to_batch(self, masks):
        normalized = []
        for m in masks:
            if m.dim() == 2:
                m = m.unsqueeze(0)  # [H, W] -> [1, H, W]
            normalized.append(m)

        target_h, target_w = normalized[0].shape[-2:]
        resized = []
        for m in normalized:
            if m.shape[-2:] != (target_h, target_w):
                m = torch.nn.functional.interpolate(
                    m.unsqueeze(1), size=(target_h, target_w), mode="nearest"
                ).squeeze(1)
            resized.append(m)

        batch = torch.cat(resized, dim=0)  # -> [N, H, W]
        return (batch,)


NODE_CLASS_MAPPINGS = {
    "MaskBatchToList": MaskBatchToList,
    "MaskListToBatch": MaskListToBatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskBatchToList": "Mask Batch To List",
    "MaskListToBatch": "Mask List To Batch",
}