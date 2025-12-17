import numpy as np
import cv2


class HistogramEntropy:
    """Ентропія Шеннона для гістограми інтенсивностей (0..255)."""

    @staticmethod
    def calculate_histogram_gray(img_gray: np.ndarray) -> np.ndarray:
        if img_gray.ndim != 2:
            raise ValueError("Очікується grayscale (2D) зображення")
        if img_gray.dtype != np.uint8:
            img_gray = np.clip(img_gray, 0, 255).astype(np.uint8)

        # range=(0,256) щоб 255 точно враховувався
        hist, _ = np.histogram(img_gray, bins=256, range=(0, 256))
        return hist.astype(np.int64)

    def entropy(self, img_gray: np.ndarray) -> float:
        hist = self.calculate_histogram_gray(img_gray)
        total = hist.sum()
        if total == 0:
            return 0.0

        p = hist[hist > 0].astype(np.float64) / float(total)
        h = -np.sum(p * np.log2(p))
        return float(h)


class AssessmentMethods:
    """Оцінки якості: RMS (root mean square) між двома гістограмами."""

    @staticmethod
    def rms(hist1, hist2) -> float:
        h1 = np.asarray(hist1, dtype=np.float64)
        h2 = np.asarray(hist2, dtype=np.float64)
        if h1.shape != h2.shape:
            raise ValueError("Гістограми повинні мати однакову довжину")
        return float(np.sqrt(np.mean((h1 - h2) ** 2)))


class ImageAndHistogram:
    """
    Гістограма, нормалізація, еквалізація.
    Еквалізація робиться через CDF (дискретний аналог перетворення) :contentReference[oaicite:2]{index=2}
    """

    def __init__(self):
        self.assessment = AssessmentMethods()
        self.entropy_calc = HistogramEntropy()

    @staticmethod
    def to_gray(img_bgr: np.ndarray) -> np.ndarray:
        if img_bgr.ndim == 2:
            gray = img_bgr
        else:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        return gray

    @staticmethod
    def calculate_histogram_gray(img_gray: np.ndarray) -> np.ndarray:
        return HistogramEntropy.calculate_histogram_gray(img_gray)

    @staticmethod
    def calculate_normalized_histogram(hist: np.ndarray) -> np.ndarray:
        h = np.asarray(hist, dtype=np.float64)
        s = h.sum()
        if s == 0:
            return h
        return h / s

    @staticmethod
    def equalize_gray(img_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Еквалізація для grayscale:
        1) hist -> p(rk) -> cdf
        2) map = round(255 * cdf) (з поправкою на cdf_min, щоб не "залипати" в темному)
        """
        if img_gray.ndim != 2:
            raise ValueError("Очікується grayscale (2D) зображення")

        if img_gray.dtype != np.uint8:
            img_gray = np.clip(img_gray, 0, 255).astype(np.uint8)

        hist = ImageAndHistogram.calculate_histogram_gray(img_gray).astype(np.float64)
        total = img_gray.size
        if total == 0:
            return img_gray.copy(), np.arange(256, dtype=np.uint8)

        prob = hist / float(total)
        cdf = np.cumsum(prob)

        # стандартний варіант з cdf_min (краще для дуже темних/світлих фото)
        cdf_nonzero = cdf[cdf > 0]
        cdf_min = float(cdf_nonzero.min()) if cdf_nonzero.size else 0.0
        denom = (1.0 - cdf_min) if (1.0 - cdf_min) > 1e-12 else 1.0
        eq_map = np.floor(((cdf - cdf_min) / denom) * 255.0 + 0.5).astype(np.uint8)

        flat = img_gray.ravel()
        eq = eq_map[flat].reshape(img_gray.shape)
        return eq, eq_map

    @staticmethod
    def equalize_color_bgr(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Еквалізація кольорового зображення акуратно:
        переводимо в YCrCb, еквалізуємо тільки Y, повертаємо назад.
        """
        if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
            raise ValueError("Очікується BGR з 3 каналами")

        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
        y_eq, eq_map = ImageAndHistogram.equalize_gray(y)
        ycrcb[:, :, 0] = y_eq
        out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        return out, eq_map

    def entropy_gray(self, img_gray: np.ndarray) -> float:
        return self.entropy_calc.entropy(img_gray)

    def metrics(self, img_before_bgr: np.ndarray, img_after_bgr: np.ndarray) -> dict:
        g1 = self.to_gray(img_before_bgr)
        g2 = self.to_gray(img_after_bgr)

        h1 = self.calculate_histogram_gray(g1)
        h2 = self.calculate_histogram_gray(g2)

        return {
            "entropy_before": self.entropy_gray(g1),
            "entropy_after": self.entropy_gray(g2),
            "rms_hist": self.assessment.rms(h1, h2),
        }
