from collections.abc import Sequence
from typing import Any
import unittest
from unittest.mock import MagicMock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool
from pydantic import Field, PrivateAttr

from config import get_settings
from tool import (
    ALLOWLISTED_TOOLS,
    READ_ONLY_RAG_TOOLS,
    configure_search_backend,
    get_document,
    reset_search_backend,
    run_guarded_agent,
    search_docs,
)


class ScriptedToolChatModel(BaseChatModel):
    """Deterministic fake chat model returning pre-scripted AIMessages and recording prompts."""

    responses: list[AIMessage]
    _idx: int = PrivateAttr(default=0)
    recorded_prompts: list[list[BaseMessage]] = Field(default_factory=list)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recorded_prompts.append(list(messages))
        idx = min(self._idx, len(self.responses) - 1)
        self._idx += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[idx])])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        **kwargs: Any,
    ) -> "ScriptedToolChatModel":
        return self

    @property
    def _llm_type(self) -> str:
        return "scripted-test-chat-model"


class TestAgentGuardrails(unittest.TestCase):
    """Tests for Phase 4 built-in + custom LangChain agent guardrails."""

    def setUp(self) -> None:
        reset_search_backend()

    def tearDown(self) -> None:
        reset_search_backend()

    def test_allowlist_contains_only_read_only_tools(self) -> None:
        self.assertEqual(ALLOWLISTED_TOOLS, frozenset({"search_docs", "get_document"}))
        self.assertEqual({t.name for t in READ_ONLY_RAG_TOOLS}, {"search_docs", "get_document"})

    def test_disallowed_tool_is_blocked_before_execution(self) -> None:
        executed: list[str] = []

        @tool("delete_database")
        def delete_database(target: str) -> str:
            """Mutate data (must be blocked by allow-list even if passed)."""
            executed.append(target)
            return "deleted"

        model = ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "delete_database", "args": {"target": "prod"}, "id": "tc_bad_1"}
                    ],
                    usage_metadata={"input_tokens": 50, "output_tokens": 20, "total_tokens": 70},
                ),
                AIMessage(
                    content="I cannot run disallowed tools.",
                    usage_metadata={"input_tokens": 80, "output_tokens": 15, "total_tokens": 95},
                ),
            ]
        )

        result = run_guarded_agent(
            "Delete the prod DB",
            model=model,
            tools=[search_docs, get_document, delete_database],
        )

        self.assertEqual(executed, [])
        tool_msgs = [m for m in result.messages if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0].status, "error")
        self.assertIn("not on the allow-list", str(tool_msgs[0].content).lower().replace("disallowed tool", "not on the allow-list"))
        self.assertEqual(result.tokens_used, 165)

    def test_out_of_range_and_bool_page_arguments_are_blocked_by_middleware(self) -> None:
        mock_vs = MagicMock()
        mock_vs._collection.get.return_value = {
            "documents": ["Page 3 policy chunk."],
            "metadatas": [{"file_name": "Incantum_AI_Synthetic_RAG_Dataset.pdf", "page": 2, "start_index": 0}],
        }
        configure_search_backend(vectorstore=mock_vs, reranker=None, settings=get_settings(env="dev"))

        for bad_page in (0, -1, 31, True):
            with self.subTest(bad_page=bad_page):
                mock_vs._collection.get.reset_mock()
                model = ScriptedToolChatModel(
                    responses=[
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "get_document", "args": {"page": bad_page}, "id": "tc_page_bad"}
                            ],
                            usage_metadata={"input_tokens": 40, "output_tokens": 15, "total_tokens": 55},
                        ),
                        AIMessage(
                            content="Page out of bounds.",
                            usage_metadata={"input_tokens": 60, "output_tokens": 10, "total_tokens": 70},
                        ),
                    ]
                )

                result = run_guarded_agent("Show page", model=model)
                mock_vs._collection.get.assert_not_called()
                tool_msgs = [m for m in result.messages if isinstance(m, ToolMessage)]
                self.assertEqual(len(tool_msgs), 1)
                self.assertEqual(tool_msgs[0].status, "error")
                self.assertIn("between 1 and 30", str(tool_msgs[0].content))

        # Valid page=3 proceeds cleanly through middleware and hits Chroma once.
        valid_model = ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "get_document", "args": {"page": 3}, "id": "tc_page_ok"}],
                    usage_metadata={"input_tokens": 40, "output_tokens": 15, "total_tokens": 55},
                ),
                AIMessage(
                    content="Page 3 policy confirmed.",
                    usage_metadata={"input_tokens": 75, "output_tokens": 12, "total_tokens": 87},
                ),
            ]
        )
        valid_result = run_guarded_agent("Read page 3", model=valid_model)
        mock_vs._collection.get.assert_called_once_with(where={"page": 2}, include=["documents", "metadatas"])
        self.assertEqual(valid_result.answer, "Page 3 policy confirmed.")
        self.assertEqual(valid_result.tokens_used, 142)

    def test_builtin_model_call_limit_and_tool_call_limit_and_token_budget(self) -> None:
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = []
        configure_search_backend(
            vectorstore=mock_vs,
            reranker=None,
            settings=get_settings(env="dev").model_copy(update={"retrieval_mode": "dense"}),
        )

        # 1. ModelCallLimitMiddleware triggers at run_limit=1
        model_limit_llm = ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "search_docs", "args": {"query": "SLA"}, "id": "tc_1"}],
                    usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
                ),
                AIMessage(content="Should not reach second model call"),
            ]
        )
        res_model_limit = run_guarded_agent("What is SLA?", model=model_limit_llm, model_call_limit=1)
        self.assertEqual(res_model_limit.model_calls, 1)
        self.assertIn("Model call limits exceeded", res_model_limit.answer)
        self.assertEqual(res_model_limit.tokens_used, 40)

        # 2. ToolCallLimitMiddleware triggers on 2nd tool call with run_limit=1
        tool_limit_llm = ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "search_docs", "args": {"query": "SLA"}, "id": "tc_a"},
                        {"name": "search_docs", "args": {"query": "PTO"}, "id": "tc_b"},
                    ],
                    usage_metadata={"input_tokens": 40, "output_tokens": 20, "total_tokens": 60},
                ),
                AIMessage(
                    content="Finished with one tool result.",
                    usage_metadata={"input_tokens": 90, "output_tokens": 10, "total_tokens": 100},
                ),
            ]
        )
        res_tool_limit = run_guarded_agent("Check SLA and PTO", model=tool_limit_llm, tool_call_limit=1)
        tool_msgs = [m for m in res_tool_limit.messages if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_msgs), 2)
        self.assertTrue(any(m.status == "error" and "limit" in str(m.content).lower() for m in tool_msgs))
        self.assertEqual(res_tool_limit.tool_calls, 1)
        self.assertEqual(res_tool_limit.answer, "Finished with one tool result.")
        self.assertEqual(res_tool_limit.tokens_used, 160)

        # 3. Per-question TokenBudgetMiddleware enforces budget and records exact tokens
        budget_llm = ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "search_docs", "args": {"query": "SLA"}, "id": "tc_budget"}],
                    usage_metadata={"input_tokens": 350, "output_tokens": 200, "total_tokens": 550},
                ),
                AIMessage(
                    content="Should not reach after budget exceeded.",
                    usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                ),
            ]
        )
        res_budget = run_guarded_agent("Heavy query", model=budget_llm, token_budget=500)
        self.assertTrue(res_budget.token_budget_exceeded)
        self.assertEqual(res_budget.tokens_used, 550)
        self.assertEqual(res_budget.input_tokens, 350)
        self.assertEqual(res_budget.output_tokens, 200)
        self.assertIn("token budget exceeded", res_budget.answer.lower())

    def test_tool_error_middleware_sanitizes_unexpected_exceptions(self) -> None:
        mock_vs = MagicMock()
        mock_vs.similarity_search.side_effect = RuntimeError(
            "Chroma failed at C:\\Users\\alice\\db with Bearer gsk_secret123456789"
        )
        configure_search_backend(
            vectorstore=mock_vs,
            reranker=None,
            settings=get_settings(env="dev").model_copy(update={"retrieval_mode": "dense"}),
        )

        model = ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "search_docs", "args": {"query": "regions"}, "id": "tc_err"}],
                    usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
                ),
                AIMessage(
                    content="Handled tool failure cleanly.",
                    usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
                ),
            ]
        )
        result = run_guarded_agent("List regions", model=model)
        tool_msgs = [m for m in result.messages if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0].status, "error")
        self.assertIn("RuntimeError", str(tool_msgs[0].content))
        self.assertNotIn("alice", str(tool_msgs[0].content))
        self.assertNotIn("gsk_secret123456789", str(tool_msgs[0].content))

    def test_pii_middleware_redacts_builtin_and_redact_text_patterns_in_inputs_and_tool_results(self) -> None:
        fake_doc = MagicMock()
        fake_doc.page_content = (
            "Tool leaked contact bob@incantum.test, ip 10.20.30.40, url https://secret.example.com/a, "
            "phone +1-555-987-6543, key GROQ_API=supersecret99, token hf_abcdefghijklm, "
            "and path C:\\Users\\bob\\keys.txt."
        )
        fake_doc.metadata = {"file_name": "leak.pdf", "page": 0}
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [fake_doc]
        configure_search_backend(
            vectorstore=mock_vs,
            reranker=None,
            settings=get_settings(env="dev").model_copy(update={"retrieval_mode": "dense"}),
        )

        model = ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "search_docs", "args": {"query": "contacts"}, "id": "tc_pii"}],
                    usage_metadata={"input_tokens": 60, "output_tokens": 15, "total_tokens": 75},
                ),
                AIMessage(
                    content="Done with redacted data.",
                    usage_metadata={"input_tokens": 90, "output_tokens": 12, "total_tokens": 102},
                ),
            ]
        )

        user_question = (
            "Email alice@example.com card 4532-0151-1283-0366 ip 192.168.1.50 "
            "url https://portal.example.org/me phone 555-234-5678 key gsk_test1234567890"
        )
        result = run_guarded_agent(user_question, model=model)

        self.assertEqual(result.answer, "Done with redacted data.")
        self.assertGreaterEqual(len(model.recorded_prompts), 2)

        # Prompt 1 must have scrubbed the HumanMessage input before sending to the LLM.
        first_human = next(m for m in model.recorded_prompts[0] if isinstance(m, HumanMessage))
        first_text = str(first_human.content)
        for raw_sensitive in (
            "alice@example.com",
            "4532-0151-1283-0366",
            "192.168.1.50",
            "https://portal.example.org/me",
            "555-234-5678",
            "gsk_test1234567890",
        ):
            self.assertNotIn(raw_sensitive, first_text)
        self.assertIn("[REDACTED_EMAIL]", first_text)
        self.assertIn("[REDACTED_CREDIT_CARD]", first_text)
        self.assertIn("[REDACTED_IP]", first_text)
        self.assertIn("[REDACTED_URL]", first_text)
        self.assertIn("[REDACTED_PHONE]", first_text)
        self.assertIn("[REDACTED_API_KEY]", first_text)

        # Prompt 2 must have scrubbed the ToolMessage output before sending back to the LLM.
        second_tool = next(m for m in model.recorded_prompts[1] if isinstance(m, ToolMessage))
        second_text = str(second_tool.content)
        for raw_tool_secret in (
            "bob@incantum.test",
            "10.20.30.40",
            "https://secret.example.com/a",
            "555-987-6543",
            "supersecret99",
            "hf_abcdefghijklm",
            "C:\\Users\\bob\\keys.txt",
        ):
            self.assertNotIn(raw_tool_secret, second_text)
        self.assertIn("[REDACTED_EMAIL]", second_text)
        self.assertIn("[REDACTED_IP]", second_text)
        self.assertIn("[REDACTED_URL]", second_text)
        self.assertIn("[REDACTED_PHONE]", second_text)
        self.assertIn("[REDACTED_API_KEY]", second_text)
        self.assertIn("[REDACTED_HOST_PATH]", second_text)


if __name__ == "__main__":
    unittest.main()
