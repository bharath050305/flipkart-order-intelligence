# Transcript: 02_policy_cod_refund_timeline

Mode: MOCK_LLM (default, zero API keys, zero network calls)

## Turn 1 (thread_id=`tx_policy_2`)

**User:** If I paid cash on delivery, how long until my refund shows up?

**Detected intent:** `policy`

**Retrieved chunks:**

- `[0.6491]` (cod_refund_timeline) Refunds are initiated within 24-48 hours of the returned item passing a quality check at the warehouse, and typically reflect in the bank account within 5-7 business days after initiation.
- `[0.5904]` (prepaid_refund_timeline) Card refunds typically take 5-7 business days to reflect after the refund is initiated, while UPI and wallet refunds are usually credited within 24-48 hours.
- `[0.5775]` (cod_refund_timeline) For Cash on Delivery (COD) orders, refunds are issued to the customer's bank account or Flipkart wallet, since there is no original payment instrument to refund to.

**Assistant (structured JSON):**

```json
{
  "answer": "Refunds are initiated within 24-48 hours of the returned item passing a quality check at the warehouse, and typically reflect in the bank account within 5-7 business days after initiation. Card refunds typically take 5-7 business days to reflect after the refund is initiated, while UPI and wallet refunds are usually credited within 24-48 hours.",
  "source": "policy_kb",
  "confidence": 0.6491,
  "grounded": true,
  "retrieved_docs": [
    "cod_refund_timeline",
    "prepaid_refund_timeline"
  ]
}
```

