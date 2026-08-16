# Part 2 Report -- Product Image Categoriser

```

======================================================================
Loading cached features
======================================================================
train features: (55000, 512)  val: (5000, 512)  test: (10000, 512)

======================================================================
TASK 3 -- Feature extraction: train classifier head only
======================================================================
Backbone: ResNet-18 (ImageNet-pretrained), input size 224x224, early/middle layers (conv1, layer1-3) frozen for this stage.
Head: Linear(512,256) -> ReLU -> Dropout(0.3) -> Linear(256,10)
Optimizer: Adam, lr=0.001, batch_size=256, epochs=15
  epoch  1/15  train_loss=0.5253  val_acc=0.8790
  epoch  2/15  train_loss=0.3560  val_acc=0.8904
  epoch  3/15  train_loss=0.3234  val_acc=0.8950
  epoch  4/15  train_loss=0.3043  val_acc=0.9012
  epoch  5/15  train_loss=0.2892  val_acc=0.9044
  epoch  6/15  train_loss=0.2781  val_acc=0.9028
  epoch  7/15  train_loss=0.2676  val_acc=0.9052
  epoch  8/15  train_loss=0.2585  val_acc=0.9048
  epoch  9/15  train_loss=0.2506  val_acc=0.9114
  epoch 10/15  train_loss=0.2462  val_acc=0.9072
  epoch 11/15  train_loss=0.2382  val_acc=0.9064
  epoch 12/15  train_loss=0.2301  val_acc=0.9134
  epoch 13/15  train_loss=0.2247  val_acc=0.9124
  epoch 14/15  train_loss=0.2224  val_acc=0.9086
  epoch 15/15  train_loss=0.2146  val_acc=0.9134

Feature-extraction-only final val accuracy: 0.9134

======================================================================
TASK 4 -- Fine-tuning check
======================================================================
Feature-extraction val accuracy 0.9134 >= 0.8 bar: feature extraction alone was sufficient, fine-tuning was not required.
Before/after (n/a, no fine-tuning run): 0.9134 -> 0.9134

======================================================================
TASK 5 -- Final test-set evaluation
======================================================================
Final held-out TEST accuracy: 0.9073

10x10 confusion matrix (rows=true, cols=pred):
         T-sh  Trou  Pull  Dres  Coat  Sand  Shir  Snea   Bag  Ankl
T-shirt   897     2    12    19     3     0    63     0     3     1
Trouser     2   970     2    20     1     1     3     0     1     0
Pullove    21     0   883    11    39     0    44     0     2     0
  Dress    17     4    12   918    16     0    32     0     1     0
   Coat     1     0    53    38   829     0    77     0     2     0
 Sandal     1     0     0     0     0   961     0    26     0    12
  Shirt   144     0    50    37    52     0   711     0     5     1
Sneaker     0     0     0     0     0     8     0   970     0    22
    Bag     5     0     0     3     1     1     5     0   985     0
Ankle b     0     0     0     1     0    10     0    39     1   949

Per-class precision/recall/F1:
  T-shirt/top    precision=0.8244  recall=0.8970  f1=0.8592  support=1000
  Trouser        precision=0.9939  recall=0.9700  f1=0.9818  support=1000
  Pullover       precision=0.8725  recall=0.8830  f1=0.8777  support=1000
  Dress          precision=0.8768  recall=0.9180  f1=0.8969  support=1000
  Coat           precision=0.8810  recall=0.8290  f1=0.8542  support=1000
  Sandal         precision=0.9796  recall=0.9610  f1=0.9702  support=1000
  Shirt          precision=0.7604  recall=0.7110  f1=0.7349  support=1000
  Sneaker        precision=0.9372  recall=0.9700  f1=0.9533  support=1000
  Bag            precision=0.9850  recall=0.9850  f1=0.9850  support=1000
  Ankle boot     precision=0.9635  recall=0.9490  f1=0.9562  support=1000

======================================================================
TASK 6 -- Confusion pattern analysis
======================================================================
  Shirt <-> T-shirt/top: 144 + 63 = 207 confused examples
  Shirt <-> Coat: 52 + 77 = 129 confused examples
  Shirt <-> Pullover: 50 + 44 = 94 confused examples

  Shirt vs T-shirt/top: both are upper-body garments photographed flat/front-on at 28x28 resolution, sharing a near-identical rectangular torso silhouette with short sleeve stubs; the only distinguishing cues (collar, button placket) are only a few pixels wide and are easily lost at this resolution, so the classifier plausibly conflates them.

  Shirt vs Coat: both are long-sleeved upper-body garments with a similar boxy outline; a Coat differs mainly by being slightly bulkier/longer, a cue that is subtle at low resolution, making the two silhouettes easy to confuse.

  Shirt vs Pullover: both share a boxy torso-plus-sleeves silhouette without a clearly visible front opening at 28x28 resolution, so the model has little signal beyond overall garment outline to separate them.

======================================================================
TASK 7/8 -- Save artifact + sample images
======================================================================
Saved full model (backbone + head) state_dict to C:\Users\bhara\Downloads\flipkart-order-intelligence\models\product_classifier.pt
Sanity check passed: reloaded model predictions match in-memory model on sample images.
Exported 8 real test-split images to C:\Users\bhara\Downloads\flipkart-order-intelligence\data\sample_images: ['00_bag.png', '01_ankle_boot.png', '02_sneaker.png', '03_coat.png', '04_shirt.png', '05_pullover.png', '06_t-shirt_top.png', '07_dress.png']
```
