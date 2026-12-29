"""Versioned geometry correction; the user-pinned runtime remains untouched."""
import cv2
import numpy as np
from third_party.VietLPR_v2.inference import LPR


def ordered_quad(quad):
    """Use physical-image left/right edges, independent of OpenCV rectangle angle.

    Text lines in this dataset are upright with moderate perspective. Reusing the
    detector's square-input axis order can rotate a physically horizontal line
    by 90 degrees after anisotropic scaling back into the original plate image.
    """
    q = np.asarray(quad, np.float32).reshape(4, 2)
    if not np.isfinite(q).all() or len(np.unique(q, axis=0)) != 4:
        raise ValueError('Invalid line quadrilateral')
    xs = q[np.argsort(q[:, 0], kind='stable')]
    left = xs[:2][np.argsort(xs[:2, 1], kind='stable')]
    right = xs[2:][np.argsort(xs[2:, 1], kind='stable')]
    result = np.array([left[0],right[0],right[1],left[1]],np.float32)
    if not cv2.isContourConvex(result) or cv2.contourArea(result) <= 0:
        raise ValueError('Degenerate line quadrilateral')
    return result


class GeometryLPR(LPR):
    def detect(self, img):
        result=[]
        for quad,score in super().detect(img):
            try:result.append((ordered_quad(quad),score))
            except ValueError:continue
        return result

    def crop(self, img, quad):
        return super().crop(img, ordered_quad(quad))
