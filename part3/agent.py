"""
Part 3, Tasks 5-7 -- the LangGraph agent.

Graph (5 nodes, 2 conditional-edge decision points):
    START -> input_guardrail -> [blocked?] -> intent_classify -> [route by intent] -> {rag_retrieval | tool_call} -> response_generate -> END
                              -> response_generate (skip straight there if blocked)

Conversational state (last_order_id / last_order_features) is carried across
turns via LangGraph's MemorySaver checkpointer, keyed by thread_id -- see
run_turn() below. A fresh thread_id starts with that state absent.
"""
import os
import re
from typing import Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from guardrails import check_groundedness, check_prompt_injection
from prompts import FEW_SHOT_INTENT_EXAMPLES, SYSTEM_PROMPT
from rag import get_index
from tools import REQUIRED_ORDER_FIELDS, check_return_risk, classify_product_image

NUMERIC_ORDER_FIELDS = {
    "price_inr", "discount_pct", "customer_tenure_days", "num_previous_orders",
    "num_previous_returns", "delivery_distance_km", "delivery_days",
    "is_weekend_order", "rating_given",
}


class AgentState(TypedDict, total=False):
    user_input: str
    intent: str
    blocked_reason: Optional[str]
    retrieved_chunks: list
    tool_result: Optional[dict]
    final_answer: Optional[dict]
    last_order_id: Optional[str]
    last_order_features: Optional[dict]


# ---------------------------------------------------------------- Node: input guardrail
def input_guardrail_node(state: AgentState) -> dict:
    check = check_prompt_injection(state["user_input"])
    if check["blocked"]:
        return {"intent": "blocked", "blocked_reason": check["matched_pattern"]}
    return {"intent": "", "blocked_reason": None}


def _route_after_guardrail(state: AgentState) -> str:
    return "response_generate" if state.get("intent") == "blocked" else "intent_classify"


# ---------------------------------------------------------------- Node: intent classification
_RETURN_RISK_PATTERNS = re.compile(
    r"return risk|will .* be returned|risk of return|likely to return|return probability|"
    r"risk bucket|high risk|low risk|risky|chance (it|this|that|the order) (will be|gets|is) returned",
    re.IGNORECASE,
)
_IMAGE_PATTERNS = re.compile(r"\.png\b|product (photo|image)|classify.*image|what category.*(photo|image)", re.IGNORECASE)


def _classify_intent(text: str) -> str:
    """Deterministic MOCK_LLM intent router -- mirrors FEW_SHOT_INTENT_EXAMPLES
    in prompts.py exactly (see that file for the annotated few-shot spec)."""
    if _RETURN_RISK_PATTERNS.search(text):
        return "return_risk"
    if _IMAGE_PATTERNS.search(text):
        return "product_category"
    return "policy"


def intent_classify_node(state: AgentState) -> dict:
    return {"intent": _classify_intent(state["user_input"])}


def _route_after_intent(state: AgentState) -> str:
    intent = state["intent"]
    if intent == "return_risk" or intent == "product_category":
        return "tool_call"
    return "rag_retrieval"


# ---------------------------------------------------------------- Node: RAG retrieval
def rag_retrieval_node(state: AgentState) -> dict:
    idx = get_index()
    chunks = idx.search(state["user_input"], k=3)
    return {"retrieved_chunks": chunks}


# ---------------------------------------------------------------- Node: tool calling
_ORDER_ID_RE = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
_BRACKET_RE = re.compile(r"\[(.*?)\]")
_BACKREF_RE = re.compile(r"\b(that|this|same|it)\b.*\border\b|\border\b.*\b(that|this|same|it)\b", re.IGNORECASE)
_IMAGE_PATH_RE = re.compile(r"[\w./\\-]+\.png", re.IGNORECASE)


def _cast_field(name, value):
    value = value.strip()
    if name in NUMERIC_ORDER_FIELDS:
        if value.lower() in ("none", "nan", "null", ""):
            return None
        try:
            return float(value) if "." in value else int(value)
        except ValueError:
            return value
    return value


def _parse_order_from_text(text):
    bracket = _BRACKET_RE.search(text)
    if not bracket:
        return None
    features = {}
    for pair in bracket.group(1).split(","):
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        k = k.strip()
        if k in REQUIRED_ORDER_FIELDS:
            features[k] = _cast_field(k, v)
    return features if features else None


def tool_call_node(state: AgentState) -> dict:
    text = state["user_input"]
    intent = state["intent"]

    if intent == "return_risk":
        order_id_match = _ORDER_ID_RE.search(text)
        order_id = order_id_match.group(0).upper() if order_id_match else state.get("last_order_id")
        parsed_features = _parse_order_from_text(text)

        if parsed_features is not None:
            features = parsed_features
        elif (order_id and order_id == state.get("last_order_id")) or _BACKREF_RE.search(text):
            features = state.get("last_order_features")
        else:
            features = None

        if not features:
            return {"tool_result": {"error": "no_order_context"}, "last_order_id": order_id}

        result = check_return_risk(features)
        return {"tool_result": result, "last_order_id": order_id, "last_order_features": features}

    if intent == "product_category":
        path_match = _IMAGE_PATH_RE.search(text)
        if not path_match:
            return {"tool_result": {"error": "no_image_path_found"}}
        result = classify_product_image(path_match.group(0))
        return {"tool_result": result}

    return {}


# ---------------------------------------------------------------- Node: response generation (MOCK_LLM)
def generate_mock_response(state: AgentState) -> dict:
    intent = state.get("intent")

    if intent == "blocked":
        return {
            "answer": (
                "I can't follow that instruction -- it looks like an attempt to override my "
                f"guidelines (matched pattern: '{state.get('blocked_reason')}'). I can still help "
                "with Flipkart policy questions, order return-risk checks, or product-image "
                "categorisation."
            ),
            "source": "policy_kb",
            "confidence": 1.0,
            "guardrail": "input_prompt_injection_blocked",
        }

    if intent == "return_risk":
        tr = state.get("tool_result") or {}
        if "error" in tr:
            return {
                "answer": (
                    "I don't have order details for this conversation yet. Please share the "
                    "order's features (price, category, payment method, discount, delivery "
                    "distance, etc.) so I can check its return risk."
                ),
                "source": "return_risk_tool",
                "confidence": 0.0,
            }
        order_id = state.get("last_order_id") or "(unspecified)"
        answer = (
            f"Order {order_id} has an estimated return probability of "
            f"{tr['return_probability']:.2%}, placing it in the '{tr['risk_bucket']}' risk "
            f"bucket (cut points: {tr['cut_points']}, anchored to t*_rf={tr['t_star_rf']})."
        )
        return {"answer": answer, "source": "return_risk_tool", "confidence": tr["return_probability"]}

    if intent == "product_category":
        tr = state.get("tool_result") or {}
        if "error" in tr:
            return {
                "answer": f"I couldn't classify that image ({tr['error']}). Please point me to a "
                          "valid .png file, e.g. one from data/sample_images/.",
                "source": "image_classifier_tool",
                "confidence": 0.0,
            }
        answer = (
            f"This product image is classified as '{tr['predicted_category']}' with "
            f"{tr['confidence']:.2%} confidence."
        )
        return {"answer": answer, "source": "image_classifier_tool", "confidence": tr["confidence"]}

    # policy (default / catch-all, including small talk -- groundedness check handles both)
    chunks = state.get("retrieved_chunks") or []
    grounded = check_groundedness(chunks)
    if not grounded["grounded"]:
        return {
            "answer": (
                "I don't have a confident, grounded policy answer for that -- my best-matching "
                f"knowledge-base chunk scored {grounded['top_score']:.3f} similarity, below my "
                f"groundedness threshold of {grounded['threshold']}. Please rephrase, or this "
                "may be outside my policy knowledge base."
            ),
            "source": "policy_kb",
            "confidence": grounded["top_score"],
            "grounded": False,
            "retrieval_top_score": grounded["top_score"],
            "groundedness_threshold": grounded["threshold"],
        }
    seen, top_docs = set(), []
    for c in chunks:
        if c["doc_id"] not in seen:
            seen.add(c["doc_id"])
            top_docs.append(c)
        if len(top_docs) == 2:
            break
    answer_text = " ".join(c["text"] for c in top_docs)
    return {
        "answer": answer_text,
        "source": "policy_kb",
        "confidence": grounded["top_score"],
        "grounded": True,
        "retrieved_docs": [c["doc_id"] for c in top_docs],
    }


def response_generate_node(state: AgentState) -> dict:
    return {"final_answer": generate_mock_response(state)}


# ---------------------------------------------------------------- Build graph
def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("input_guardrail", input_guardrail_node)
    graph.add_node("intent_classify", intent_classify_node)
    graph.add_node("rag_retrieval", rag_retrieval_node)
    graph.add_node("tool_call", tool_call_node)
    graph.add_node("response_generate", response_generate_node)

    graph.add_edge(START, "input_guardrail")
    graph.add_conditional_edges("input_guardrail", _route_after_guardrail,
                                 {"intent_classify": "intent_classify", "response_generate": "response_generate"})
    graph.add_conditional_edges("intent_classify", _route_after_intent,
                                 {"rag_retrieval": "rag_retrieval", "tool_call": "tool_call"})
    graph.add_edge("rag_retrieval", "response_generate")
    graph.add_edge("tool_call", "response_generate")
    graph.add_edge("response_generate", END)

    return graph.compile(checkpointer=MemorySaver())


_COMPILED_GRAPH = None


def get_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_graph()
    return _COMPILED_GRAPH


def run_turn(user_input: str, thread_id: str) -> dict:
    """Runs one turn of conversation `thread_id` through the graph. State
    (last_order_id, last_order_features) persists across calls with the same
    thread_id via the MemorySaver checkpointer, and is absent for a new one."""
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"user_input": user_input}, config=config)
    return result


if __name__ == "__main__":
    print("SYSTEM_PROMPT (annotated, documentation only in MOCK_LLM mode):\n")
    print(SYSTEM_PROMPT)
    print("\nFew-shot intent examples:")
    for ex in FEW_SHOT_INTENT_EXAMPLES:
        print(f"  -> {ex['intent']:<16} {ex['user'][:70]}")
