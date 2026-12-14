import unittest
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

try:
    from backend.main import app, questions_store, sessions_store
except ImportError:
    from main import app, questions_store, sessions_store


class TestBackendEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        sessions_store.clear()
        questions_store.clear()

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

    def test_create_and_retrieve_session(self):
        create_res = self.client.post(
            "/sessions",
            json={"candidate_name": "Ada Lovelace", "interview_type": "technical"},
        )
        self.assertEqual(create_res.status_code, 201)
        created = create_res.json()

        get_res = self.client.get(f"/sessions/{created['session_id']}")
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(get_res.json(), created)

    def test_get_session_returns_matching_stored_session(self):
        first = self.client.post(
            "/sessions",
            json={"candidate_name": "Alice", "interview_type": "behavioral"},
        ).json()
        second = self.client.post(
            "/sessions",
            json={"candidate_name": "Bob", "interview_type": "hr"},
        ).json()

        res = self.client.get(f"/sessions/{second['session_id']}")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), second)
        self.assertNotEqual(res.json(), first)

    def test_get_session_unknown_id_returns_404(self):
        unknown_id = str(uuid4())
        res = self.client.get(f"/sessions/{unknown_id}")
        self.assertEqual(res.status_code, 404)
        self.assertEqual(res.json(), {"detail": "Session not found"})

    def test_get_session_invalid_uuid_returns_422(self):
        for bad_id in ("not-a-uuid", "123", "abc-def"):
            with self.subTest(session_id=bad_id):
                res = self.client.get(f"/sessions/{bad_id}")
                self.assertEqual(res.status_code, 422)

    def _create_sample_session(self, candidate_name="Ada Lovelace", interview_type="technical"):
        res = self.client.post(
            "/sessions",
            json={"candidate_name": candidate_name, "interview_type": interview_type},
        )
        self.assertEqual(res.status_code, 201)
        return res.json()

    def test_update_session_status_success_and_get_reflects_update(self):
        created = self._create_sample_session()
        session_id = created["session_id"]

        in_progress_res = self.client.patch(
            f"/sessions/{session_id}/status",
            json={"status": "in_progress"},
        )
        self.assertEqual(in_progress_res.status_code, 200)
        expected_in_progress = {**created, "status": "in_progress"}
        self.assertEqual(in_progress_res.json(), expected_in_progress)

        get_res = self.client.get(f"/sessions/{session_id}")
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(get_res.json(), expected_in_progress)

        completed_res = self.client.patch(
            f"/sessions/{session_id}/status",
            json={"status": "completed"},
        )
        self.assertEqual(completed_res.status_code, 200)
        expected_completed = {**created, "status": "completed"}
        self.assertEqual(completed_res.json(), expected_completed)

        get_after_complete = self.client.get(f"/sessions/{session_id}")
        self.assertEqual(get_after_complete.status_code, 200)
        self.assertEqual(get_after_complete.json(), expected_completed)

    def test_update_session_status_valid_cancellations(self):
        created_session = self._create_sample_session()
        cancel_created = self.client.patch(
            f"/sessions/{created_session['session_id']}/status",
            json={"status": "cancelled"},
        )
        self.assertEqual(cancel_created.status_code, 200)
        self.assertEqual(cancel_created.json()["status"], "cancelled")

        in_progress_session = self._create_sample_session()
        self.client.patch(
            f"/sessions/{in_progress_session['session_id']}/status",
            json={"status": "in_progress"},
        )
        cancel_in_progress = self.client.patch(
            f"/sessions/{in_progress_session['session_id']}/status",
            json={"status": "cancelled"},
        )
        self.assertEqual(cancel_in_progress.status_code, 200)
        self.assertEqual(cancel_in_progress.json()["status"], "cancelled")

    def test_update_session_status_invalid_value_returns_422(self):
        created = self._create_sample_session()
        session_id = created["session_id"]

        for bad_payload in (
            {"status": "paused"},
            {"status": "123"},
            {"status": ""},
            {"status": "IN_PROGRESS"},
            {},
        ):
            with self.subTest(payload=bad_payload):
                res = self.client.patch(f"/sessions/{session_id}/status", json=bad_payload)
                self.assertEqual(res.status_code, 422)

    def test_update_session_status_unknown_session_returns_404(self):
        unknown_id = str(uuid4())
        res = self.client.patch(
            f"/sessions/{unknown_id}/status",
            json={"status": "in_progress"},
        )
        self.assertEqual(res.status_code, 404)
        self.assertEqual(res.json(), {"detail": "Session not found"})

    def test_update_session_status_invalid_transition_returns_400(self):
        created = self._create_sample_session()
        session_id = created["session_id"]

        # created -> completed is invalid
        res_skip = self.client.patch(
            f"/sessions/{session_id}/status",
            json={"status": "completed"},
        )
        self.assertEqual(res_skip.status_code, 400)
        self.assertEqual(self.client.get(f"/sessions/{session_id}").json()["status"], "created")

        # created -> created is invalid
        res_same = self.client.patch(
            f"/sessions/{session_id}/status",
            json={"status": "created"},
        )
        self.assertEqual(res_same.status_code, 400)

        # Move to in_progress, then test in_progress -> created (invalid)
        self.client.patch(
            f"/sessions/{session_id}/status",
            json={"status": "in_progress"},
        )
        res_back = self.client.patch(
            f"/sessions/{session_id}/status",
            json={"status": "created"},
        )
        self.assertEqual(res_back.status_code, 400)
        self.assertEqual(self.client.get(f"/sessions/{session_id}").json()["status"], "in_progress")

    def test_terminal_status_cannot_be_changed(self):
        # Completed is terminal
        completed_session = self._create_sample_session()
        cid = completed_session["session_id"]
        self.client.patch(f"/sessions/{cid}/status", json={"status": "in_progress"})
        self.client.patch(f"/sessions/{cid}/status", json={"status": "completed"})

        for next_status in ("created", "in_progress", "cancelled", "completed"):
            with self.subTest(terminal="completed", target=next_status):
                res = self.client.patch(
                    f"/sessions/{cid}/status",
                    json={"status": next_status},
                )
                self.assertEqual(res.status_code, 400)
        self.assertEqual(self.client.get(f"/sessions/{cid}").json()["status"], "completed")

        # Cancelled is terminal
        cancelled_session = self._create_sample_session()
        xid = cancelled_session["session_id"]
        self.client.patch(f"/sessions/{xid}/status", json={"status": "cancelled"})

        for next_status in ("created", "in_progress", "completed", "cancelled"):
            with self.subTest(terminal="cancelled", target=next_status):
                res = self.client.patch(
                    f"/sessions/{xid}/status",
                    json={"status": next_status},
                )
                self.assertEqual(res.status_code, 400)
        self.assertEqual(self.client.get(f"/sessions/{xid}").json()["status"], "cancelled")

    def _create_sample_question(
        self,
        question_text="Explain Python's GIL.",
        interview_type="technical",
        difficulty="medium",
    ):
        res = self.client.post(
            "/questions",
            json={
                "question_text": question_text,
                "interview_type": interview_type,
                "difficulty": difficulty,
            },
        )
        self.assertEqual(res.status_code, 201)
        return res.json()

    def test_create_question_success(self):
        res = self.client.post(
            "/questions",
            json={
                "question_text": "  Describe a challenging bug you fixed.  ",
                "interview_type": "behavioral",
                "difficulty": "easy",
            },
        )
        self.assertEqual(res.status_code, 201)
        data = res.json()
        self.assertEqual(data["question_text"], "Describe a challenging bug you fixed.")
        self.assertEqual(data["interview_type"], "behavioral")
        self.assertEqual(data["difficulty"], "easy")
        UUID(data["question_id"])

    def test_list_questions_returns_all_and_empty_initially(self):
        empty_res = self.client.get("/questions")
        self.assertEqual(empty_res.status_code, 200)
        self.assertEqual(empty_res.json(), [])

        q1 = self._create_sample_question("Q1", "technical", "easy")
        q2 = self._create_sample_question("Q2", "hr", "hard")

        list_res = self.client.get("/questions")
        self.assertEqual(list_res.status_code, 200)
        self.assertEqual(list_res.json(), [q1, q2])

    def test_get_question_by_id_success(self):
        q1 = self._create_sample_question("Q1", "technical", "medium")
        q2 = self._create_sample_question("Q2", "behavioral", "hard")

        res = self.client.get(f"/questions/{q2['question_id']}")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), q2)
        self.assertNotEqual(res.json(), q1)

    def test_list_questions_filtering(self):
        q_tech_easy = self._create_sample_question("Tech Easy", "technical", "easy")
        q_tech_hard = self._create_sample_question("Tech Hard", "technical", "hard")
        q_beh_easy = self._create_sample_question("Beh Easy", "behavioral", "easy")
        q_hr_med = self._create_sample_question("HR Med", "hr", "medium")

        by_type = self.client.get("/questions", params={"interview_type": "technical"})
        self.assertEqual(by_type.status_code, 200)
        self.assertEqual(by_type.json(), [q_tech_easy, q_tech_hard])

        by_diff = self.client.get("/questions", params={"difficulty": "easy"})
        self.assertEqual(by_diff.status_code, 200)
        self.assertEqual(by_diff.json(), [q_tech_easy, q_beh_easy])

        by_both = self.client.get(
            "/questions",
            params={"interview_type": "technical", "difficulty": "hard"},
        )
        self.assertEqual(by_both.status_code, 200)
        self.assertEqual(by_both.json(), [q_tech_hard])

        no_match = self.client.get(
            "/questions",
            params={"interview_type": "hr", "difficulty": "easy"},
        )
        self.assertEqual(no_match.status_code, 200)
        self.assertEqual(no_match.json(), [])
        self.assertNotIn(q_hr_med, no_match.json())

    def test_question_validation_returns_422(self):
        bad_payloads = [
            {"question_text": "", "interview_type": "technical", "difficulty": "easy"},
            {"question_text": "   ", "interview_type": "technical", "difficulty": "easy"},
            {"question_text": "Valid?", "interview_type": "sales", "difficulty": "easy"},
            {"question_text": "Valid?", "interview_type": "technical", "difficulty": "expert"},
            {"question_text": "Valid?", "interview_type": "technical"},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                res = self.client.post("/questions", json=payload)
                self.assertEqual(res.status_code, 422)

        for bad_filter in (
            {"interview_type": "invalid"},
            {"difficulty": "impossible"},
        ):
            with self.subTest(query=bad_filter):
                res = self.client.get("/questions", params=bad_filter)
                self.assertEqual(res.status_code, 422)

        for bad_id in ("not-a-uuid", "123"):
            with self.subTest(question_id=bad_id):
                res = self.client.get(f"/questions/{bad_id}")
                self.assertEqual(res.status_code, 422)

    def test_get_question_unknown_id_returns_404(self):
        unknown_id = str(uuid4())
        res = self.client.get(f"/questions/{unknown_id}")
        self.assertEqual(res.status_code, 404)
        self.assertEqual(res.json(), {"detail": "Question not found"})


if __name__ == "__main__":
    unittest.main()
