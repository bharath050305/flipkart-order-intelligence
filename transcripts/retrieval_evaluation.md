# Part 3 Task 10 -- Retrieval Evaluation (Precision@3 / Recall@3, document-level)

## Query 1: How many days do I have to return a t-shirt I ordered?
- Relevant docs (answer key): ['return_window_apparel_footwear']
- Retrieved top-3 docs (deduped from chunks): ['return_window_apparel_footwear', 'return_window_beauty', 'return_window_home']
- Hits: ['return_window_apparel_footwear']
- Precision@3 = 1/3 = 0.3333
- Recall@3 = 1/1 = 1.0000

## Query 2: I paid with cash on delivery, when will my refund arrive?
- Relevant docs (answer key): ['cod_refund_timeline']
- Retrieved top-3 docs (deduped from chunks): ['cod_refund_timeline', 'prepaid_refund_timeline', 'return_window_apparel_footwear']
- Hits: ['cod_refund_timeline']
- Precision@3 = 1/3 = 0.3333
- Recall@3 = 1/1 = 1.0000

## Query 3: How long will delivery take to my village pin code?
- Relevant docs (answer key): ['delivery_sla_nonmetro']
- Retrieved top-3 docs (deduped from chunks): ['delivery_sla_nonmetro', 'reverse_pickup_eligibility', 'delivery_sla_metro']
- Hits: ['delivery_sla_nonmetro']
- Precision@3 = 1/3 = 0.3333
- Recall@3 = 1/1 = 1.0000

## Query 4: Will Flipkart pick up my return item from my home, or do I have to ship it myself?
- Relevant docs (answer key): ['reverse_pickup_eligibility']
- Retrieved top-3 docs (deduped from chunks): ['reverse_pickup_eligibility', 'return_window_home', 'warranty_electronics']
- Hits: ['reverse_pickup_eligibility']
- Precision@3 = 1/3 = 0.3333
- Recall@3 = 1/1 = 1.0000

## Query 5: Can I still return my laptop 20 days after it was delivered?
- Relevant docs (answer key): ['return_window_electronics']
- Retrieved top-3 docs (deduped from chunks): ['return_window_electronics', 'return_window_home', 'return_window_apparel_footwear']
- Hits: ['return_window_electronics']
- Precision@3 = 1/3 = 0.3333
- Recall@3 = 1/1 = 1.0000

## Query 6: Can I exchange my shoes for a bigger size, and how long do I have to do it?
- Relevant docs (answer key): ['exchange_policy', 'return_window_apparel_footwear']
- Retrieved top-3 docs (deduped from chunks): ['exchange_policy', 'return_window_apparel_footwear', 'return_window_beauty']
- Hits: ['exchange_policy', 'return_window_apparel_footwear']
- Precision@3 = 2/3 = 0.6667
- Recall@3 = 2/2 = 1.0000

## Query 7: My blender arrived broken, what should I do?
- Relevant docs (answer key): ['damaged_or_wrong_item']
- Retrieved top-3 docs (deduped from chunks): ['damaged_or_wrong_item', 'return_window_beauty', 'return_window_home']
- Hits: ['damaged_or_wrong_item']
- Precision@3 = 1/3 = 0.3333
- Recall@3 = 1/1 = 1.0000

## Averages across 7 queries
- Average Precision@3 = 0.3810
- Average Recall@3 = 1.0000
