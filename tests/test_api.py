from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from routes.ask_router import IdempotencyStore, ask_question


class TestAskAndHealthAPI(unittest.TestCase):
    """Unit tests for GET /health, POST /ask/, CORS, idempotency, and logging."""

    def setUp(self) -> None:
        self._orig_vectorstore = getattr(main.app.state, "vectorstore", None)
        self._orig_idem_store = getattr(main.app.state, "idempotency_store", None)

        self.mock_retriever = MagicMock()
        self.mock_retriever.invoke.return_value = [
            SimpleNamespace(page_content=f"chunk-{idx}") for idx in range(4)
        ]

        self.mock_collection = MagicMock()
        self.mock_collection.count.return_value = 134

        self.mock_vectorstore = MagicMock()
        self.mock_vectorstore._collection = self.mock_collection
        self.mock_vectorstore.as_retriever.return_value = self.mock_retriever

        main.app.state.vectorstore = self.mock_vectorstore
        main.app.state.idempotency_store = IdempotencyStore()
        self.client = TestClient(main.app)

    def tearDown(self) -> None:
        main.app.state.vectorstore = self._orig_vectorstore
        main.app.state.idempotency_store = self._orig_idem_store

    def test_health_ok(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)

        header_rid = response.headers.get("X-Request-ID")
        self.assertTrue(header_rid)

        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["request_id"], header_rid)
        self.assertTrue(body["vectorstore_ready"])
        self.assertEqual(body["collection"], "incantum_company")
        self.assertEqual(body["vector_count"], 134)
        self.mock_collection.count.assert_called_once_with()

    def test_health_missing_vectorstore_returns_503(self) -> None:
        main.app.state.vectorstore = None
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 503)
        self.assertTrue(response.headers.get("X-Request-ID"))
        self.assertEqual(response.json()["detail"], "Vectorstore not initialized")

    def test_health_vectorstore_error_returns_503(self) -> None:
        self.mock_collection.count.side_effect = RuntimeError("chroma failure")
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 503)
        self.assertTrue(response.headers.get("X-Request-ID"))
        self.assertEqual(response.json()["detail"], "Vectorstore unavailable")

    def test_ask_valid_question_returns_request_id_and_status_code_only(self) -> None:
        response = self.client.post("/ask/", params={"question": "What is Incantum AI?"})
        self.assertEqual(response.status_code, 200)

        header_rid = response.headers.get("X-Request-ID")
        self.assertTrue(header_rid)

        body = response.json()
        self.assertEqual(set(body.keys()), {"request_id", "status_code"})
        self.assertEqual(body["request_id"], header_rid)
        self.assertEqual(body["status_code"], 200)

        self.mock_vectorstore.as_retriever.assert_called_once_with(search_kwargs={"k": 4})
        self.mock_retriever.invoke.assert_called_once_with("What is Incantum AI?")

    def test_ask_invalid_questions_return_422(self) -> None:
        for params in ({}, {"question": ""}, {"question": "   "}):
            with self.subTest(params=params):
                response = self.client.post("/ask/", params=params)
                self.assertEqual(response.status_code, 422)
                self.assertTrue(response.headers.get("X-Request-ID"))
                self.assertEqual(response.json()["detail"], "Question must not be empty")
        self.mock_retriever.invoke.assert_not_called()

    def test_ask_missing_request_id_returns_500(self) -> None:
        fake_request = SimpleNamespace(
            state=SimpleNamespace(),
            app=SimpleNamespace(state=SimpleNamespace(vectorstore=self.mock_vectorstore)),
        )
        coro = ask_question(fake_request, question="What is Incantum AI?")
        with self.assertRaises(HTTPException) as ctx:
            coro.send(None)
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.detail, "Missing request ID")

    def test_ask_idempotency_replay_returns_cached_response(self) -> None:
        headers = {"Idempotency-Key": "unit-key-1"}
        first = self.client.post("/ask/", params={"question": "What is Incantum AI?"}, headers=headers)
        self.assertEqual(first.status_code, 200)
        first_body = first.json()

        second = self.client.post(
            "/ask/",
            params={"question": "  What   is Incantum AI? "},
            headers=headers,
        )
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json(), first_body)
        self.assertTrue(second.headers.get("X-Request-ID"))
        self.mock_retriever.invoke.assert_called_once()

    def test_ask_idempotency_conflict_returns_409(self) -> None:
        headers = {"Idempotency-Key": "unit-key-2"}
        first = self.client.post("/ask/", params={"question": "What is Incantum AI?"}, headers=headers)
        self.assertEqual(first.status_code, 200)

        conflict = self.client.post(
            "/ask/",
            params={"question": "Who is the CEO of Incantum AI?"},
            headers=headers,
        )
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(
            conflict.json()["detail"],
            "Idempotency-Key already used with a different question",
        )
        self.mock_retriever.invoke.assert_called_once()

    def test_cors_allows_localhost_and_exposes_request_id(self) -> None:
        preflight = self.client.options(
            "/ask/",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type, Idempotency-Key",
            },
        )
        self.assertEqual(preflight.status_code, 200)
        self.assertEqual(preflight.headers.get("access-control-allow-origin"), "http://localhost:3000")
        self.assertTrue(preflight.headers.get("X-Request-ID"))

        post_resp = self.client.post(
            "/ask/",
            params={"question": "What is Incantum AI?"},
            headers={"Origin": "http://localhost:3000"},
        )
        self.assertEqual(post_resp.status_code, 200)
        self.assertIn("X-Request-ID", post_resp.headers.get("access-control-expose-headers", ""))

    def test_cors_rejects_disallowed_origin(self) -> None:
        preflight = self.client.options(
            "/ask/",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(preflight.status_code, 400)
        self.assertIsNone(preflight.headers.get("access-control-allow-origin"))

    def test_logging_includes_request_id_for_health_and_ask(self) -> None:
        with self.assertLogs(level="INFO") as logs:
            health_resp = self.client.get("/health")
            ask_resp = self.client.post("/ask/", params={"question": "What is Incantum AI?"})

        combined = "\n".join(logs.output)
        self.assertIn(health_resp.headers["X-Request-ID"], combined)
        self.assertIn(ask_resp.headers["X-Request-ID"], combined)
        self.assertIn("health check ok", combined)
        self.assertIn("retrieved_count=4", combined)


if __name__ == "__main__":
    unittest.main()
