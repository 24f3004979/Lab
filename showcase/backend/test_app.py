import base64
import io
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import app


class InferenceApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_catalog_lists_all_projects_and_unavailable_reasons(self) -> None:
        response = self.client.get("/api/inference/catalog")
        self.assertEqual(response.status_code, 200)
        projects = response.json()["projects"]
        self.assertEqual(len(projects), 8)
        brain_mri = next(project for project in projects if project["project_id"] == "brain-mri")
        self.assertFalse(brain_mri["available"])
        self.assertIn("no trained checkpoint", brain_mri["reason"])

    def test_churn_adapter_runs_saved_state_dict(self) -> None:
        response = self.client.post(
            "/api/inference/customer-churn",
            json={
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(result["prediction"], {"churn", "no churn"})
        self.assertGreaterEqual(result["churn_probability"], 0)
        self.assertLessEqual(result["churn_probability"], 1)

    def test_churn_rejects_unknown_raw_categories(self) -> None:
        response = self.client.post(
            "/api/inference/customer-churn",
            json={"gender": "unknown"},
        )
        self.assertEqual(response.status_code, 422)

    def test_sentiment_adapter_uses_checkpoint_vocabulary(self) -> None:
        response = self.client.post(
            "/api/inference/sentiment-sequence",
            json={"text": "A thoughtful and enjoyable movie"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(result["prediction"], {"positive", "negative"})
        self.assertGreaterEqual(result["positive_probability"], 0)
        self.assertLessEqual(result["positive_probability"], 1)

    def test_both_generators_and_discriminators_load(self) -> None:
        for generator in ("cnn", "mlp"):
            response = self.client.post(
                "/api/inference/face-generation",
                json={"seed": 17, "generator": generator, "discriminator": generator},
            )
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertEqual((result["width"], result["height"]), (64, 64))
            self.assertTrue(base64.b64decode(result["image_png_base64"]).startswith(b"\x89PNG"))
            self.assertEqual(result["discriminator"], generator)
            self.assertGreaterEqual(result["discriminator_score"], 0)
            self.assertLessEqual(result["discriminator_score"], 1)

    def test_satellite_classifier_runs_local_artifact(self) -> None:
        image_buffer = io.BytesIO()
        Image.new("RGB", (32, 32), "white").save(image_buffer, format="PNG")
        response = self.client.post(
            "/api/inference/satellite-classification",
            files={"file": ("sample.png", image_buffer.getvalue(), "image/png")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn(response.json()["prediction"], {"cloudy", "desert", "green_area", "water"})

    def test_digit_pipeline_runs_local_artifact(self) -> None:
        image_buffer = io.BytesIO()
        Image.new("L", (28, 28), 0).save(image_buffer, format="PNG")
        response = self.client.post(
            "/api/inference/digit-recognition",
            files={"file": ("digit.png", image_buffer.getvalue(), "image/png")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn(str(response.json()["prediction"]), set("0123456789"))

    def test_unavailable_project_is_explicit(self) -> None:
        response = self.client.post("/api/inference/brain-mri")
        self.assertEqual(response.status_code, 409)
        self.assertIn("no trained checkpoint", response.json()["detail"])

    def test_invalid_upload_is_rejected_before_model_loading(self) -> None:
        response = self.client.post(
            "/api/inference/satellite-classification",
            files={"file": ("sample.txt", b"not an image", "text/plain")},
        )
        self.assertEqual(response.status_code, 415)


if __name__ == "__main__":
    unittest.main()
