"""Measure directional brightness contrast inside and outside crater candidates."""

import cv2
import numpy as np


def directional_contrast(gray: np.ndarray, circles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the interior and exterior first angular harmonic amplitudes."""
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.8)
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    cos, sin = np.cos(angles), np.sin(angles)
    fractions = np.array([0.30, 0.55, 0.75, 1.50, 1.85])[:, None]
    interior = np.empty(len(circles))
    exterior = np.empty(len(circles))
    for i, (x, y, radius) in enumerate(circles):
        distances = radius * fractions
        samples = cv2.remap(
            blurred,
            (x + distances * cos).astype(np.float32),
            (y + distances * sin).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        harmonic = 2 * (samples @ cos + 1j * (samples @ sin)) / len(angles)
        interior[i] = abs(harmonic[:3].mean())
        exterior[i] = abs(harmonic[3:].mean())
    return interior, exterior


def interior_contrast_ratio(gray: np.ndarray, circles: np.ndarray) -> np.ndarray:
    """Compare the interior amplitude to the exterior, using a one-level floor."""
    interior, exterior = directional_contrast(gray, circles)
    return interior / (exterior + 1)
