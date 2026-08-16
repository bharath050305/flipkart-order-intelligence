"""
Part 3, Task 1 -- Flipkart-style policy knowledge base.

Each document is 2-4 short sentences. Documents are the unit of "relevance" for
retrieval evaluation (Task 10); chunking happens sentence-wise downstream in
build_index.py, with every chunk keeping a pointer back to its parent doc_id.
"""

POLICY_DOCS = [
    {
        "doc_id": "return_window_apparel_footwear",
        "title": "Return window -- Apparel & Footwear",
        "text": (
            "Apparel and footwear items can be returned within 30 days of delivery. "
            "The item must be unworn, unwashed, and returned with original tags and packaging attached. "
            "Footwear returned without the original shoebox may be rejected at pickup."
        ),
    },
    {
        "doc_id": "return_window_electronics",
        "title": "Return window -- Electronics",
        "text": (
            "Electronics such as phones, laptops, and headphones can be returned within 10 days of delivery. "
            "The item must include all original accessories, manuals, and the invoice. "
            "Physical damage or a missing IMEI/serial match will void return eligibility."
        ),
    },
    {
        "doc_id": "return_window_home",
        "title": "Return window -- Home & Furniture",
        "text": (
            "Home and furniture products can be returned within 15 days of delivery. "
            "Large furniture items require the original packaging for reverse pickup to be scheduled. "
            "Assembled furniture is eligible for return only if the defect is reported within 48 hours of delivery."
        ),
    },
    {
        "doc_id": "return_window_beauty",
        "title": "Return window -- Beauty & Personal Care",
        "text": (
            "Beauty and personal care products are returnable within 7 days of delivery only if the seal or "
            "shrink-wrap is unbroken. "
            "Opened or used beauty products cannot be returned for hygiene reasons, except in the case of a "
            "manufacturing defect or wrong item delivered."
        ),
    },
    {
        "doc_id": "cod_refund_timeline",
        "title": "COD refund timeline",
        "text": (
            "For Cash on Delivery (COD) orders, refunds are issued to the customer's bank account or Flipkart "
            "wallet, since there is no original payment instrument to refund to. "
            "Refunds are initiated within 24-48 hours of the returned item passing a quality check at the "
            "warehouse, and typically reflect in the bank account within 5-7 business days after initiation."
        ),
    },
    {
        "doc_id": "prepaid_refund_timeline",
        "title": "Prepaid refund timeline",
        "text": (
            "For prepaid orders (card, UPI, wallet), refunds are credited back to the original payment method. "
            "Card refunds typically take 5-7 business days to reflect after the refund is initiated, while UPI "
            "and wallet refunds are usually credited within 24-48 hours."
        ),
    },
    {
        "doc_id": "delivery_sla_metro",
        "title": "Delivery SLA -- Metro cities",
        "text": (
            "Standard delivery to metro cities is 2-4 business days from order confirmation. "
            "Same-day and next-day delivery is available on select items in serviceable metro pin codes for "
            "Flipkart Plus members."
        ),
    },
    {
        "doc_id": "delivery_sla_nonmetro",
        "title": "Delivery SLA -- Non-metro / rural areas",
        "text": (
            "Delivery to non-metro and rural pin codes typically takes 5-9 business days depending on courier "
            "serviceability in the area. "
            "Remote pin codes with limited courier coverage may experience an additional 2-3 day delay, which "
            "is shown on the product page before checkout."
        ),
    },
    {
        "doc_id": "reverse_pickup_eligibility",
        "title": "Reverse pickup eligibility",
        "text": (
            "Reverse pickup (a courier collecting the returned item from the customer's address) is offered "
            "automatically in all pin codes where Flipkart's logistics partners provide pickup service. "
            "In pin codes without reverse pickup coverage, the customer must self-ship the item and upload the "
            "courier receipt to receive a refund."
        ),
    },
    {
        "doc_id": "exchange_policy",
        "title": "Exchange policy",
        "text": (
            "Apparel and footwear can be exchanged for a different size within the same 30-day return window, "
            "subject to stock availability of the requested size. "
            "Only one exchange is allowed per order line item; a second exchange request must go through the "
            "standard return-and-reorder flow instead."
        ),
    },
    {
        "doc_id": "damaged_or_wrong_item",
        "title": "Damaged, defective, or wrong item received",
        "text": (
            "If an item arrives damaged, defective, or different from what was ordered, the customer should "
            "report it within 48 hours of delivery using the 'Report Issue' option on the order page. "
            "These cases bypass the normal return window restrictions and qualify for a full refund or free "
            "replacement, whichever the customer prefers."
        ),
    },
    {
        "doc_id": "cancellation_policy",
        "title": "Order cancellation policy",
        "text": (
            "Orders can be cancelled free of charge any time before the item is dispatched from the warehouse. "
            "Once an order has been dispatched, it can no longer be cancelled and must instead be returned "
            "after delivery following the standard return process for that product category."
        ),
    },
    {
        "doc_id": "non_returnable_items",
        "title": "Non-returnable item categories",
        "text": (
            "Certain categories -- including innerwear, perishable groceries, gift cards, and made-to-order "
            "products -- are non-returnable except in the case of a genuine manufacturing defect. "
            "This is always disclosed on the product page under 'Return Policy' before purchase, so customers "
            "can check eligibility before ordering."
        ),
    },
    {
        "doc_id": "warranty_electronics",
        "title": "Warranty coverage for electronics",
        "text": (
            "Electronics come with a manufacturer warranty, typically ranging from 6 months to 2 years "
            "depending on the brand and product type. "
            "Warranty claims after the return window has closed are handled directly by the manufacturer's "
            "authorized service center, not through Flipkart's return flow."
        ),
    },
    {
        "doc_id": "cod_availability",
        "title": "Cash on Delivery availability",
        "text": (
            "Cash on Delivery is available on most orders below a value threshold and in pin codes where the "
            "courier partner supports COD collection. "
            "High-value electronics above the COD limit, or orders to certain remote pin codes, may only be "
            "available for prepaid checkout."
        ),
    },
]
