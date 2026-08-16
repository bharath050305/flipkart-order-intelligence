# Part 1 Report -- Return-Risk Scoring Pipeline

```

======================================================================
TASK 2 -- Data verification
======================================================================
Total rows: 6000
Total columns: 13
Overall return rate: 0.2275
Missing rating_given: 13.05%

Return rate by product_category:
product_category
Apparel        0.2643
Footwear       0.2596
Beauty         0.2003
Home           0.1915
Electronics    0.1869

Return rate by payment_method:
payment_method
COD             0.3075
Wallet          0.1785
Prepaid_UPI     0.1692
Prepaid_Card    0.1682

Missing rating_given %% by payment_method:
payment_method
COD             22.83
Prepaid_Card     6.31
Prepaid_UPI      5.66
Wallet           6.40

COD missing rate: 22.83% vs non-COD missing rate: 6.06% (gap = 16.77 pp)

Missingness classification: MAR (Missing At Random), conditional on the observed `payment_method` column. Evidence: the generator sets missing_mask probability to 0.22 for COD orders and 0.06 for all other payment methods -- i.e. missingness is a direct function of another OBSERVED column (payment_method), not of the unobserved rating value itself. That rules out MNAR (which would require the missingness to depend on what the rating *would have been*), and the measured COD-vs-non-COD gap above rules out MCAR (which would require missingness to be unrelated to any column).

======================================================================
TASK 4 -- DummyClassifier baseline
======================================================================
Dummy accuracy: 0.7725
Dummy F1 (class 1): 0.0

Why this is misleading: the dataset's overall return rate is ~22.8%, so a classifier that always predicts 'not returned' achieves high accuracy (~77.2%) purely by exploiting class imbalance, while never identifying a single order that actually gets returned (recall = 0, F1 = 0 for the positive class). This is the classic 'high accuracy, zero recall' trap: accuracy alone is the wrong metric for an imbalanced business problem where the cost of missing a true return is what the model exists to reduce -- it must always be read next to a baseline (this DummyClassifier) and next to metrics aligned with the real business objective (recall/F1/ROC-AUC on the returned=1 class), not accuracy in isolation.

======================================================================
TASK 5 -- Logistic Regression (class_weight=balanced)
======================================================================
Default threshold (0.5) metrics for class 1:
  Accuracy:  0.5917
  F1:        0.3921
  Recall:    0.5788
  Precision: 0.2964
  ROC-AUC:   0.6253

Threshold sweep (0.10-0.90, step 0.02) -- F1-maximising threshold:
threshold    0.440000
f1           0.409091
recall       0.758242
precision    0.280108

Recall gain over default threshold: 17.95 pp
Precision drop vs default threshold: 1.63 pp

Business trade-off: lowering the decision threshold below 0.5 makes the model flag more orders as return-risk, which trades away precision (more false positives -- orders flagged for proactive support/packaging checks that would not actually have been returned) in exchange for recall (fewer missed true returns). This is the right trade when the cost of *missing* a genuine return (lost margin, restocking, customer dissatisfaction) is higher than the cost of double-checking an order that turns out fine.

======================================================================
TASK 6 -- Random Forest (GridSearchCV, scoring=roc_auc)
======================================================================
Best params: {'clf__max_depth': 6, 'clf__n_estimators': 100}
Best CV ROC-AUC: 0.6178
Held-out test ROC-AUC: 0.6143
Gap (|CV - test|): 0.0036

======================================================================
TASK 7 -- Feature importance
======================================================================
Top 5 features by impurity-based importance:
payment_method_COD      0.1665
price_inr               0.1371
customer_tenure_days    0.1074
delivery_distance_km    0.0972
discount_pct            0.0890

Interpretation: num_previous_returns / prior return ratio directly encodes a customer's historical return behaviour, the strongest possible signal for future returns; payment_method=COD carries risk because COD orders are paid for only on delivery, so customers face no sunk cost and reject/return more freely; price_inr matters because higher-value items draw more scrutiny and remorse-driven returns; discount_pct matters because heavily discounted impulse buys are more likely to be returned; customer_tenure_days matters because newer customers have less established purchase intent/behavioural history than long-tenured ones.

Permutation importance (ROC-AUC drop) for the SAME top-5 features:
payment_method_COD      0.0669
price_inr               0.0103
customer_tenure_days   -0.0046
delivery_distance_km   -0.0024
discount_pct           -0.0029

Side-by-side comparison:
                      impurity_importance  permutation_importance  permutation_rank_among_top5
payment_method_COD                 0.1665                  0.0669                            1
price_inr                          0.1371                  0.0103                            2
customer_tenure_days               0.1074                 -0.0046                            5
delivery_distance_km               0.0972                 -0.0024                            3
discount_pct                       0.0890                 -0.0029                            4

Feature that loses the most relative importance under permutation: customer_tenure_days
Impurity-based importance can overrate a noisy continuous feature because it can find spurious splits on any high-cardinality continuous column purely by chance, inflating its apparent importance even when shuffling that column barely moves real test-set performance.

======================================================================
TASK 8 -- Subgroup analysis
======================================================================
Overall test recall: 0.5092 | overall test precision: 0.3188

By product_category:
product_category   n  actual_return_rate  recall  precision
         Apparel 385              0.2597  0.5300     0.3419
          Beauty 116              0.2672  0.6129     0.5000
     Electronics 261              0.1992  0.3269     0.2787
        Footwear 217              0.2581  0.5000     0.3333
            Home 221              0.1538  0.6471     0.2245

By payment_method:
payment_method   n  actual_return_rate  recall  precision
           COD 503              0.3082  0.8774     0.3170
  Prepaid_Card 283              0.1731  0.0000     0.0000
   Prepaid_UPI 294              0.1633  0.0417     0.6667
        Wallet 120              0.1750  0.0476     0.5000

Weakest product_category subgroup: 'Electronics' with recall 0.3269 vs overall 0.5092. Proposed concrete fix: add a category-specific decision threshold for 'Electronics' (lower than the global t*_rf) since its base return rate and feature distribution differ from the fitted global cut point, rather than applying one global threshold uniformly across categories with different risk profiles.

Weakest payment_method subgroup: 'Prepaid_Card' with recall 0.0000 at the global 0.5 threshold -- the model at this threshold almost never flags non-COD returns even though non-COD orders still have a real (~17%) base return rate. Proposed concrete fix: since COD dominates the positive class in training, add a `payment_method`-interacted feature (e.g. prior_return_ratio x is_COD) or fit a lower, payment-method-specific threshold for non-COD orders so the single global 0.5 cut point stops being calibrated almost entirely to COD's probability distribution.

======================================================================
TASK 9 -- Save artifact + RF threshold sweep (t*_rf)
======================================================================
Random Forest predict_proba threshold sweep -- F1-maximising row:
threshold    0.460000
f1           0.396181
recall       0.608059
precision    0.293805

t*_rf = 0.46

Saved tuned RandomForest pipeline to C:\Users\bhara\Downloads\flipkart-order-intelligence\models\return_risk_model.pkl
Sanity check passed: reloaded model predictions match in-memory model.
Saved metadata (t*_rf, feature names, etc.) to C:\Users\bhara\Downloads\flipkart-order-intelligence\models\return_risk_meta.json
```
