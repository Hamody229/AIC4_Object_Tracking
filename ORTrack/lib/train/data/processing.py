import torch
import torchvision.transforms as transforms
from lib.utils import TensorDict
import lib.train.data.processing_utils as prutils
import torch.nn.functional as F

# ══════════════════════════════════════════════════════════════════════════════
# AIC4 AUGMENTATION PIPELINE
# Applied AFTER cropping (uint8 numpy), BEFORE tensor transform
# Safe, mixed-domain (not UAV-only biased)
# ══════════════════════════════════════════════════════════════════════════════

_aug_transforms = [
    ('RandomBrightnessContrast', dict(brightness_limit=0.35, contrast_limit=0.35, p=0.5)),
    ('HueSaturationValue',       dict(hue_shift_limit=12, sat_shift_limit=30, val_shift_limit=25, p=0.4)),
    ('GaussianBlur',             dict(blur_limit=(3, 7), p=0.3)),
    ('GaussNoise',               dict(var_limit=(5.0, 35.0), p=0.3)),
    ('CLAHE',                    dict(clip_limit=2.5, tile_grid_size=(8, 8), p=0.1)),
    ('HorizontalFlip',           dict(p=0.5)),
    ('CoarseDropout',            dict(max_holes=4, max_height=20, max_width=20, p=0.3)),
    ('Affine',                   dict(scale=(0.85, 1.15), rotate=(-10, 10), p=0.3)),
]

_aug_pipeline = None


def _get_aug():
    global _aug_pipeline
    if _aug_pipeline is None:
        try:
            import albumentations as A
            ops = [getattr(A, name)(**kwargs) for name, kwargs in _aug_transforms]
            _aug_pipeline = A.Compose(ops)
        except ImportError:
            _aug_pipeline = False
    return _aug_pipeline


def _apply_aug(crops):
    aug = _get_aug()
    if not aug:
        return crops

    result = []
    for crop in crops:
        try:
            if crop.ndim == 3 and crop.shape[2] == 3:
                crop = aug(image=crop)['image']
        except Exception:
            pass
        result.append(crop)
    return result

# ══════════════════════════════════════════════════════════════════════════════


def stack_tensors(x):
    if isinstance(x, (list, tuple)) and isinstance(x[0], torch.Tensor):
        return torch.stack(x)
    return x


class BaseProcessing:
    """Base class for Processing."""

    def __init__(self, transform=transforms.ToTensor(),
                 template_transform=None,
                 search_transform=None,
                 joint_transform=None):

        self.transform = {
            'template': transform if template_transform is None else template_transform,
            'search': transform if search_transform is None else search_transform,
            'joint': joint_transform
        }

    def __call__(self, data: TensorDict):
        raise NotImplementedError


class STARKProcessing(BaseProcessing):
    """Main ORTrack processing pipeline"""

    def __init__(self, search_area_factor, output_sz,
                 center_jitter_factor, scale_jitter_factor,
                 mode='pair', settings=None, *args, **kwargs):

        super().__init__(*args, **kwargs)
        self.search_area_factor = search_area_factor
        self.output_sz = output_sz
        self.center_jitter_factor = center_jitter_factor
        self.scale_jitter_factor = scale_jitter_factor
        self.mode = mode
        self.settings = settings

    def _get_jittered_box(self, box, mode):

        jittered_size = box[2:4] * torch.exp(
            torch.randn(2) * self.scale_jitter_factor[mode]
        )

        max_offset = (
            jittered_size.prod().sqrt() *
            torch.tensor(self.center_jitter_factor[mode]).float()
        )

        jittered_center = (
            box[0:2] + 0.5 * box[2:4] +
            max_offset * (torch.rand(2) - 0.5)
        )

        return torch.cat(
            (jittered_center - 0.5 * jittered_size, jittered_size),
            dim=0
        )

    def __call__(self, data: TensorDict):

        # Joint transforms
        if self.transform['joint'] is not None:
            data['template_images'], data['template_anno'], data['template_masks'] = \
                self.transform['joint'](
                    image=data['template_images'],
                    bbox=data['template_anno'],
                    mask=data['template_masks']
                )

            data['search_images'], data['search_anno'], data['search_masks'] = \
                self.transform['joint'](
                    image=data['search_images'],
                    bbox=data['search_anno'],
                    mask=data['search_masks'],
                    new_roll=False
                )

        for s in ['template', 'search']:

            assert self.mode == 'sequence' or len(data[s + '_images']) == 1

            # Jitter bounding boxes
            jittered_anno = [
                self._get_jittered_box(a, s)
                for a in data[s + '_anno']
            ]

            # Validate size
            w, h = torch.stack(jittered_anno, dim=0)[:, 2], \
                   torch.stack(jittered_anno, dim=0)[:, 3]

            crop_sz = torch.ceil(
                torch.sqrt(w * h) * self.search_area_factor[s]
            )

            if (crop_sz < 1).any():
                data['valid'] = False
                return data

            # Crop
            crops, boxes, att_mask, mask_crops = prutils.jittered_center_crop(
                data[s + '_images'],
                jittered_anno,
                data[s + '_anno'],
                self.search_area_factor[s],
                self.output_sz[s],
                masks=data[s + '_masks']
            )

            # ════════════════════════════════════════
            # AUGMENT ONLY SEARCH (CRITICAL)
            if s == 'search':
                crops = _apply_aug(crops)
            # ════════════════════════════════════════
            # Transform
            data[s + '_images'], data[s + '_anno'], \
            data[s + '_att'], data[s + '_masks'] = \
                self.transform[s](
                    image=crops,
                    bbox=boxes,
                    att=att_mask,
                    mask=mask_crops,
                    joint=False
                )

            # Validate attention mask
            for ele in data[s + '_att']:
                if (ele == 1).all():
                    data['valid'] = False
                    return data

            for ele in data[s + '_att']:
                feat_size = self.output_sz[s] // 16

                mask_down = F.interpolate(
                    ele[None, None].float(),
                    size=feat_size
                ).to(torch.bool)[0]

                if (mask_down == 1).all():
                    data['valid'] = False
                    return data

        data['valid'] = True

        if data["template_masks"] is None or data["search_masks"] is None:
            data["template_masks"] = torch.zeros(
                (1, self.output_sz["template"], self.output_sz["template"])
            )
            data["search_masks"] = torch.zeros(
                (1, self.output_sz["search"], self.output_sz["search"])
            )

        # Output formatting
        if self.mode == 'sequence':
            data = data.apply(stack_tensors)
        else:
            data = data.apply(
                lambda x: x[0] if isinstance(x, list) else x
            )

        return data