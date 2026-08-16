# Transcript: 09_policy_beauty_return_window

Mode: MOCK_LLM (default, zero API keys, zero network calls)

## Turn 1 (thread_id=`tx_policy_3`)

**User:** Can I get a refund for an unopened bottle of shampoo?

**Detected intent:** `policy`

**Retrieved chunks:**

- `[0.4901]` (return_window_beauty) Opened or used beauty products cannot be returned for hygiene reasons, except in the case of a manufacturing defect or wrong item delivered.
- `[0.3821]` (cod_refund_timeline) For Cash on Delivery (COD) orders, refunds are issued to the customer's bank account or Flipkart wallet, since there is no original payment instrument to refund to.
- `[0.3753]` (prepaid_refund_timeline) For prepaid orders (card, UPI, wallet), refunds are credited back to the original payment method.

**Assistant (structured JSON):**

```json
{
  "answer": "Opened or used beauty products cannot be returned for hygiene reasons, except in the case of a manufacturing defect or wrong item delivered. For Cash on Delivery (COD) orders, refunds are issued to the customer's bank account or Flipkart wallet, since there is no original payment instrument to refund to.",
  "source": "policy_kb",
  "confidence": 0.4901,
  "grounded": true,
  "retrieved_docs": [
    "return_window_beauty",
    "cod_refund_timeline"
  ]
}
```

