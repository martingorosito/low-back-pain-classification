# Data

`Dataset_spine.csv` is the [Lower Back Pain Symptoms Dataset](https://www.kaggle.com/datasets/sammy123/lower-back-pain-symptoms-dataset)
from Kaggle: 310 patients, 12 numeric features (`Col1`–`Col12`) and the class (`Abnormal` / `Normal`).
The bottom of the file describes the attributes; `src/lbp.py` maps `Col1`–`Col12` to those names.

The first six features and the class come from the
[Vertebral Column dataset](https://archive.ics.uci.edu/dataset/212/vertebral+column) in the UCI Machine
Learning Repository (Barreto & da Rocha Neto, 2011; https://doi.org/10.24432/C5K89B), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The other six (`pelvic_slope` to
`scoliosis_slope`) were added in the Kaggle version, which does not document where they come from.

The MIT license of this repository covers the code, not the data.
