"""CPU-only MaskCut stages. Workers receive arrays, never the GPU model."""
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.linalg import eigh
import pydensecrf.densecrf as dcrf
from pydensecrf.utils import unary_from_softmax

_thread_limits = None

def init_maskcut_worker(cpu_threads):
    from threadpoolctl import threadpool_limits
    global _thread_limits
    _thread_limits = threadpool_limits(limits=cpu_threads)

def refine_mask_crf(
    image,
    mask,
    iterations=10,
    foreground_prob=0.9,
):
    """
    Refine a binary mask using the original RGB image.

    Args:
        image: PIL image.
        mask: Boolean array [H, W].
        iterations: Number of CRF inference iterations.
        foreground_prob: Confidence assigned to the coarse mask.

    Returns:
        Boolean array [H, W].
    """
    rgb = np.array(
        image.convert("RGB"),
        dtype=np.uint8,
        copy=True,
        order="C",
    )
    mask = np.asarray(mask, dtype=bool)

    if mask.shape != rgb.shape[:2]:
        raise ValueError("Image and mask dimensions must match.")

    if not 0.5 < foreground_prob < 1.0:
        raise ValueError("foreground_prob must be in (0.5, 1).")

    if iterations < 1:
        raise ValueError("iterations must be positive.")

    if not mask.any() or mask.all():
        return mask.copy()

    height, width = mask.shape

    foreground = np.where(
        mask,
        foreground_prob,
        1.0 - foreground_prob,
    ).astype(np.float32)

    probabilities = np.stack(
        [1.0 - foreground, foreground],
        axis=0,
    )

    unary = np.ascontiguousarray(
        unary_from_softmax(probabilities),
        dtype=np.float32,
    )

    crf = dcrf.DenseCRF2D(width, height, 2)
    crf.setUnaryEnergy(unary)

    crf.addPairwiseGaussian(
        sxy=3,
        compat=3,
    )
    crf.addPairwiseBilateral(
        sxy=50,
        srgb=10,
        rgbim=rgb,
        compat=5,
    )

    result = np.asarray(
        crf.inference(iterations),
        dtype=np.float32,
    ).reshape(2, height, width)

    return result.argmax(axis=0) == 1


class MaskCutCPU:
    def __init__(self, parameters):
        self.tau = parameters['tau']
        self.epsilon = parameters['epsilon']
        self.min_area_ratio = parameters['min_area_ratio']
        self.use_crf = parameters['use_crf']
        self.crf_iterations = parameters['crf_iterations']
        self.crf_foreground_prob = parameters['crf_foreground_prob']
        self.crf_min_iou = parameters['crf_min_iou']

    def _normalized_cut(self, features, covered, grid_size):
        available = ~covered.reshape(-1)

        if available.sum() < 2:
            return None

        # Suppress regions accepted during earlier iterations.
        working = features.copy()
        working[~available] = 0.0

        similarity = working @ working.T

        affinity = np.where(
            similarity > self.tau,
            1.0,
            self.epsilon,
        ).astype(np.float64)
        del similarity

        # Uniform off-diagonal affinities give no useful partition.
        upper = affinity[np.triu_indices(affinity.shape[0], k=1)]
        if upper.size == 0 or upper.min() == upper.max():
            return None
        del upper

        degree = affinity.sum(axis=1)
        inverse_sqrt_degree = 1.0 / np.sqrt(degree)

        # Symmetric normalized Laplacian:
        # L = I - D^(-1/2) A D^(-1/2).
        laplacian = (
            -affinity
            * inverse_sqrt_degree[:, None]
            * inverse_sqrt_degree[None, :]
        )
        laplacian.flat[:: laplacian.shape[0] + 1] += 1.0
        del affinity

        _, eigenvectors = eigh(
            laplacian,
            subset_by_index=[1, 1],
            check_finite=False,
            overwrite_a=True,
        )

        # Generalized NCut eigenvector:
        # (D - A)y = lambda D y.
        vector = eigenvectors[:, 0] * inverse_sqrt_degree

        if not np.isfinite(vector).all():
            raise RuntimeError("NCut produced non-finite values.")

        if np.ptp(vector) < 1e-12:
            return None

        foreground = vector > vector.mean()
        grid = foreground.reshape(grid_size, grid_size)

        foreground_corners = sum(
            bool(value)
            for value in (
                grid[0, 0],
                grid[0, -1],
                grid[-1, 0],
                grid[-1, -1],
            )
        )

        peak = int(np.argmax(np.abs(vector)))

        # Object-centric foreground-selection heuristic.
        reverse = (
            foreground_corners >= 3
            or (
                foreground_corners < 3
                and not foreground[peak]
            )
        )

        if reverse:
            foreground = ~foreground
            vector = -vector

        components, _ = ndimage.label(
            foreground.reshape(grid_size, grid_size)
        )

        seed = int(np.argmax(vector))
        row, col = divmod(seed, grid_size)
        component_id = components[row, col]

        if component_id == 0:
            return None

        return components == component_id

    @staticmethod
    def _largest_component(mask):
        components, count = ndimage.label(mask)

        if count == 0:
            return np.zeros_like(mask, dtype=bool)

        sizes = np.bincount(components.ravel())
        sizes[0] = 0

        return components == int(sizes.argmax())

    def _refine(self, image, coarse_mask):
        if not self.use_crf:
            return coarse_mask

        refined = refine_mask_crf(
            image=image,
            mask=coarse_mask,
            iterations=self.crf_iterations,
            foreground_prob=self.crf_foreground_prob,
        )

        if not refined.any():
            return None

        intersection = np.logical_and(coarse_mask, refined).sum()
        union = np.logical_or(coarse_mask, refined).sum()

        if union == 0 or intersection / union < self.crf_min_iou:
            return None

        return refined

    def generate_masks(self, image, features, grid_size):
        if not isinstance(image, Image.Image):
            raise TypeError(
                "Expected an RGB PIL image, not a tensor or BGR array."
            )

        image = image.convert("RGB")
        original_width, original_height = image.size

        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[0] != grid_size ** 2:
            raise ValueError("Feature shape does not match the patch grid.")
        if not np.isfinite(features).all():
            raise ValueError("Features contain NaN or infinity.")

        minimum_area = max(
            1,
            int(np.ceil(self.min_area_ratio * grid_size**2)),
        )

        covered = np.zeros(
            (grid_size, grid_size),
            dtype=bool,
        )
        masks = []

        while np.count_nonzero(~covered) >= max(2, minimum_area):
            candidate = self._normalized_cut(
                features,
                covered,
                grid_size,
            )

            if candidate is None:
                break

            new_region = candidate & ~covered
            new_region = self._largest_component(new_region)

            if np.count_nonzero(new_region) < minimum_area:
                break

            # Suppress the coarse region even if CRF later rejects it.
            # This prevents rediscovering the same candidate indefinitely.
            covered |= new_region

            restored = Image.fromarray(
                new_region.astype(np.uint8) * 255
            ).resize(
                (original_width, original_height),
                Image.Resampling.NEAREST,
            )

            coarse_mask = np.asarray(restored) > 0
            if not coarse_mask.any():
                continue

            refined_mask = self._refine(image, coarse_mask)

            if refined_mask is not None:
                masks.append(refined_mask)

        if not masks:
            return np.zeros(
                (0, original_height, original_width),
                dtype=bool,
            )

        return np.stack(masks, axis=0)


def generate_masks_worker(rgb, features, grid_size, parameters):
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert('RGB')
    return MaskCutCPU(parameters).generate_masks(image, features, grid_size)
