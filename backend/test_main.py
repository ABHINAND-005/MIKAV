import unittest
from uuid import UUID

from fastapi.testclient import TestClient

try:
    from backend.main import app
except ImportError:
    from main import app


class TestBackendEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_existing_endpoints_preserved(self):
        home_res = self.client.get("/")
        self.assertEqual(home_res.status_code, 200)
        self.assertEqual(home_res.json(), {"message": "Welcome to MIKAV Backend"})

        health_res = self.client.get("/health")
        self.assertEqual(health_res.status_code, 200)
        self.assertEqual(health_res.json(), {"status": "healthy"})

        api_res = self.client.get("/api")
        self.assertEqual(api_res.status_code, 200)
        self.assertEqual(api_res.json(), {"project": "MIKAV", "version": "1.0"})

        user_res = self.client.post(
            "/users",
            json={"name": "Test User", "email": "test@example.com"},
        )
        self.assertEqual(user_res.status_code, 200)
        self.assertEqual(
            user_res.json(),
            {
                "message": "User received successfully",
                "user": {"name": "Test User", "email": "test@example.com"},
            },
        )

    def test_create_session_success(self):
        res = self.client.post(
            "/sessions",
            json={"candidate_name": "Ada Lovelace", "interview_type": "technical"},
        )
        self.assertEqual(res.status_code, 201)
        data = res.json()
        self.assertEqual(data["candidate_name"], "Ada Lovelace")
        self.assertEqual(data["interview_type"], "technical")
        self.assertEqual(data["status"], "created")
        # Verify session_id is a valid UUID
        UUID(data["session_id"])

    def test_create_session_generates_unique_ids(self):
        payload = {"candidate_name": "Ada Lovelace", "interview_type": "behavioral"}
        res1 = self.client.post("/sessions", json=payload)
        res2 = self.client.post("/sessions", json=payload)
        self.assertEqual(res1.status_code, 201)
        self.assertEqual(res2.status_code, 201)
        self.assertNotEqual(res1.json()["session_id"], res2.json()["session_id"])

    def test_create_session_rejects_empty_candidate_name(self):
        for bad_name in ("", "   "):
            res = self.client.post(
                "/sessions",
                json={"candidate_name": bad_name, "interview_type": "technical"},
            )
            self.assertEqual(res.status_code, 422)

    def test_create_session_rejects_missing_fields(self):
        res = self.client.post("/sessions", json={"candidate_name": "Ada"})
        self.assertEqual(res.status_code, 422)

    def test_create_session_accepts_valid_interview_types(self):
        for interview_type in ("technical", "behavioral", "hr"):
            with self.subTest(interview_type=interview_type):
                res = self.client.post(
                    "/sessions",
                    json={"candidate_name": "Ada Lovelace", "interview_type": interview_type},
                )
                self.assertEqual(res.status_code, 201)
                data = res.json()
                self.assertEqual(data["interview_type"], interview_type)
                self.assertEqual(data["status"], "created")
                UUID(data["session_id"])

    def test_create_session_rejects_invalid_interview_types(self):
        for bad_type in ("123", "random", "sales", "", "TECHNICAL", 123):
            with self.subTest(interview_type=bad_type):
                res = self.client.post(
                    "/sessions",
                    json={"candidate_name": "Ada Lovelace", "interview_type": bad_type},
                )
                self.assertEqual(res.status_code, 422)


if __name__ == "__main__":
    unittest.main()
