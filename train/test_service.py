import io
import unittest

from fastapi.testclient import TestClient
from PIL import Image
from service import create_app


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app("baseline"))

    def test_blank_plan_is_a_refusal(self):
        image = io.BytesIO()
        Image.new("RGB", (512, 512), "white").save(image, "PNG")
        response = self.client.post("/predict", content=image.getvalue(), headers={"Content-Type": "image/png"})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["model"], "baseline")
        self.assertTrue(result["refused"])
        self.assertTrue(result["refusal"])
        self.assertEqual(result["rooms"], [])

    def test_reject_invalid_images(self):
        for mime, data, status in [
            ("text/plain", b"x", 415),
            ("image/png", b"broken", 422),
            ("image/png", bytes(5 * 1024**2 + 1), 413),
        ]:
            with self.subTest(status=status):
                response = self.client.post("/predict", content=data, headers={"Content-Type": mime})
                self.assertEqual(response.status_code, status)
