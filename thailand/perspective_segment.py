from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO


class PerspectiveSegmenter:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.model = YOLO(model_path)

    @staticmethod
    def _find_largest_mask(masks) -> np.ndarray | None:
        if len(masks) == 0:
            return None

        largest_mask = None
        max_area = 0
        for mask in masks:
            mask_np = mask.cpu().numpy()
            area = int(np.sum(mask_np > 0))
            if area > max_area:
                max_area = area
                largest_mask = mask_np
        return largest_mask

    @staticmethod
    def _process_mask_to_contour(mask: np.ndarray, image_shape) -> tuple[np.ndarray | None, np.ndarray]:
        height, width = image_shape[:2]
        mask = (mask * 255).astype(np.uint8)
        mask = cv2.resize(mask, (width, height))

        kernel = np.ones((3, 3), np.uint8)
        buffer_size = min(max(2, int(min(height * 0.05, width * 0.05))), 20)
        mask = cv2.dilate(mask, kernel, iterations=buffer_size)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, mask

        contour = max(contours, key=cv2.contourArea)
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        if len(approx) != 4:
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            box = np.intp(box)
        else:
            box = approx.reshape(4, 2)

        return box, mask

    @staticmethod
    def _order_points(points: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype="float32")

        sums = points.sum(axis=1)
        rect[0] = points[np.argmin(sums)]
        rect[2] = points[np.argmax(sums)]

        diffs = np.diff(points, axis=1)
        rect[1] = points[np.argmin(diffs)]
        rect[3] = points[np.argmax(diffs)]

        return rect

    @staticmethod
    def _perspective_transform(image: np.ndarray, ordered_points: np.ndarray) -> np.ndarray:
        top_left, top_right, bottom_right, bottom_left = ordered_points

        width_a = np.sqrt(((bottom_right[0] - bottom_left[0]) ** 2) + ((bottom_right[1] - bottom_left[1]) ** 2))
        width_b = np.sqrt(((top_right[0] - top_left[0]) ** 2) + ((top_right[1] - top_left[1]) ** 2))
        max_width = max(int(width_a), int(width_b))

        height_a = np.sqrt(((top_right[0] - bottom_right[0]) ** 2) + ((top_right[1] - bottom_right[1]) ** 2))
        height_b = np.sqrt(((top_left[0] - bottom_left[0]) ** 2) + ((top_left[1] - bottom_left[1]) ** 2))
        max_height = max(int(height_a), int(height_b))

        destination = np.array(
            [
                [10, 10],
                [max_width + 9, 10],
                [max_width + 9, max_height + 9],
                [10, max_height + 9],
            ],
            dtype="float32",
        )

        matrix = cv2.getPerspectiveTransform(ordered_points, destination)
        return cv2.warpPerspective(image, matrix, (max_width + 20, max_height + 20))

    def process_image(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        result = self.model(image, verbose=False)[0]
        image_copy = image.copy()

        if not hasattr(result, "masks") or result.masks is None:
            return image, image_copy

        largest_mask = self._find_largest_mask(result.masks.data)
        if largest_mask is None:
            return image, image_copy

        box, _ = self._process_mask_to_contour(largest_mask, image.shape)
        if box is None:
            return image, image_copy

        cv2.drawContours(image_copy, [box], -1, (0, 255, 0), 2)
        ordered_points = self._order_points(box)
        warped = self._perspective_transform(image, ordered_points)
        return warped, image_copy
