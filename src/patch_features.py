"""ResNet-18 patch-feature anomaly detector (PatchCore style).

Good training images are passed through an ImageNet-pretrained ResNet-18.
Features from layer2 and layer3 are pooled over a 3x3 neighbourhood,
concatenated, and stored as a memory bank of "normal" patch descriptors.
A test patch's anomaly score is its distance to the nearest patch in the
memory bank, so parts of the image that look unlike any good patch score high.

Reference: Roth et al., "Towards Total Recall in Industrial Anomaly
Detection" (PatchCore), CVPR 2022.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _read_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class PatchFeatureDetector:
    """Nearest-neighbour anomaly detector over ResNet-18 patch features."""

    def __init__(
        self,
        image_size=256,
        coreset_ratio=0.1,
        projection_dim=128,
        smoothing_sigma=4.0,
        batch_size=16,
        seed=0,
        device=None,
    ):
        if image_size <= 0 or image_size % 32 != 0:
            raise ValueError("image_size must be a positive multiple of 32.")
        if not 0 < coreset_ratio <= 1:
            raise ValueError("coreset_ratio must be in (0, 1].")
        self.image_size = int(image_size)
        self.coreset_ratio = float(coreset_ratio)
        self.projection_dim = int(projection_dim)
        self.smoothing_sigma = float(smoothing_sigma)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.device = torch.device(device or "cpu")

        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        backbone.eval().to(self.device)
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone = backbone
        self.memory_bank = None

    # Feature extraction -------------------------------------------------

    def _to_tensor(self, images):
        batch = []
        for image in images:
            resized = cv2.resize(
                image, (self.image_size, self.image_size),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32) / 255.0
            batch.append((resized - IMAGENET_MEAN) / IMAGENET_STD)
        array = np.stack(batch).transpose(0, 3, 1, 2)
        return torch.from_numpy(np.ascontiguousarray(array)).to(self.device)

    @torch.no_grad()
    def _embed(self, images):
        """Return patch embeddings with shape (N, C, H/8, W/8)."""
        net = self.backbone
        x = self._to_tensor(images)
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer1(x)
        layer2 = net.layer2(x)
        layer3 = net.layer3(layer2)

        # Local 3x3 aggregation gives each patch some neighbourhood context.
        layer2 = F.avg_pool2d(layer2, 3, stride=1, padding=1)
        layer3 = F.avg_pool2d(layer3, 3, stride=1, padding=1)
        layer3 = F.interpolate(
            layer3, size=layer2.shape[-2:], mode="bilinear", align_corners=False
        )
        return torch.cat([layer2, layer3], dim=1)

    def _embed_paths(self, paths):
        features = []
        for start in range(0, len(paths), self.batch_size):
            images = [_read_rgb(p) for p in paths[start:start + self.batch_size]]
            features.append(self._embed(images))
        return torch.cat(features)

    # Memory bank --------------------------------------------------------

    def _greedy_coreset(self, features):
        """Pick a subset whose patches cover the full set (k-center greedy)."""
        count = features.shape[0]
        target = max(1, int(round(count * self.coreset_ratio)))
        if target >= count:
            return features

        generator = torch.Generator().manual_seed(self.seed)
        if self.projection_dim and self.projection_dim < features.shape[1]:
            projection = torch.randn(
                features.shape[1], self.projection_dim, generator=generator
            ).to(features)
            reduced = features @ projection
        else:
            reduced = features

        selected = [int(torch.randint(count, (1,), generator=generator))]
        min_distance = torch.cdist(reduced, reduced[selected]).squeeze(1)
        for _ in range(target - 1):
            index = int(torch.argmax(min_distance))
            selected.append(index)
            distance = torch.cdist(reduced, reduced[index:index + 1]).squeeze(1)
            min_distance = torch.minimum(min_distance, distance)
        return features[selected]

    def fit(self, train_paths):
        """Build the memory bank from good training images."""
        train_paths = [Path(p) for p in train_paths]
        if not train_paths:
            raise ValueError("At least one good training image is required.")
        embeddings = self._embed_paths(train_paths)
        patches = embeddings.permute(0, 2, 3, 1).reshape(-1, embeddings.shape[1])
        self.memory_bank = self._greedy_coreset(patches).contiguous()
        return self

    # Scoring ------------------------------------------------------------

    @torch.no_grad()
    def anomaly_map(self, image):
        """Return an anomaly map at the image's original size."""
        if self.memory_bank is None:
            raise RuntimeError("Call fit() before scoring images.")
        image = np.asarray(image)
        embedding = self._embed([image])[0]
        channels, height, width = embedding.shape
        patches = embedding.permute(1, 2, 0).reshape(-1, channels)

        nearest = torch.empty(patches.shape[0], device=self.device)
        chunk = 4096
        for start in range(0, self.memory_bank.shape[0], chunk):
            distance = torch.cdist(
                patches, self.memory_bank[start:start + chunk]
            ).min(dim=1).values
            nearest = distance if start == 0 else torch.minimum(nearest, distance)

        patch_map = nearest.reshape(height, width).cpu().numpy()
        score_map = cv2.resize(
            patch_map, (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        if self.smoothing_sigma > 0:
            score_map = cv2.GaussianBlur(
                score_map, (0, 0), sigmaX=self.smoothing_sigma
            )
        return cv2.resize(
            score_map, (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)

    def score_path(self, path):
        """Return (image, anomaly_map, image_score) for one image file."""
        image = _read_rgb(path)
        score_map = self.anomaly_map(image)
        return image, score_map, float(score_map.max())
