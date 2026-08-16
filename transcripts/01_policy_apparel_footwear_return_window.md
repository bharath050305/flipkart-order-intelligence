# Transcript: 01_policy_apparel_footwear_return_window

Mode: MOCK_LLM (default, zero API keys, zero network calls)

## Turn 1 (thread_id=`tx_policy_1`)

**User:** How many days do I have to return a pair of running shoes?

**Detected intent:** `policy`

**Retrieved chunks:**

- `[0.5848]` (return_window_apparel_footwear) Apparel and footwear items can be returned within 30 days of delivery.
- `[0.4935]` (exchange_policy) Apparel and footwear can be exchanged for a different size within the same 30-day return window, subject to stock availability of the requested size.
- `[0.4363]` (return_window_apparel_footwear) Footwear returned without the original shoebox may be rejected at pickup.

**Assistant (structured JSON):**

```json
{
  "answer": "Apparel and footwear items can be returned within 30 days of delivery. Apparel and footwear can be exchanged for a different size within the same 30-day return window, subject to stock availability of the requested size.",
  "source": "policy_kb",
  "confidence": 0.5848,
  "grounded": true,
  "retrieved_docs": [
    "return_window_apparel_footwear",
    "exchange_policy"
  ]
}
```

