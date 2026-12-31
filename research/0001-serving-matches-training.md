# 0001: Does preparing a photo the way training did reduce the error?

Date: 2026-12-31
Verdict: adopt
Cites: P1, G1

## Question

The old app differed from training in three ways. It fed the embedding network a plain crop with ImageNet scaling instead of the aligned `MTCNN` face. It measured landmarks on the whole photo instead of the 300 pixel aligned face. It put two races and both genders in each other's columns. Does fixing all three lower the error on the test split?

## Experiment

[0001_serving_ab.py](0001_serving_ab.py) ran both ways of preparing a face through the same model files, on the rows of `Feature_Add.csv` with `is_training == 0`. The images were the 300 pixel aligned faces in `landmark_overlay/`. Both files are on the `feature_extraction` branch. It would have meant no if the 95% interval of the change in absolute error included zero.

## Result

684 faces, with 20 of 704 skipped because one of the two ways found no face.

| Preparation | Mean absolute error | R² | Correlation |
|---|---|---|---|
| Old app | 6.26 | 0.18 | 0.46 |
| Same as training | 5.33 | 0.36 | 0.61 |
| Always answer the mean | 6.93 | 0.00 | none |

The error fell by 0.93 points, 95% interval 0.67 to 1.19. The training notebook reports 5.07.

Not tested: original photos, which are not in the repository. The images used here have landmark numbers drawn on them. The effect of each of the three fixes on its own was not separated. The old way was rebuilt from the old code, not run through the old app.

Also checked: the committed FairFace weights agreed with the training labels on 500 faces for gender (95%), race (87%) and age (75%), and the JSON copy of the regressor predicted exactly what the pickle did on 200 random rows.

## What would change this

A run on the original photos that shows no gain, or a model trained again with a different preparation.
