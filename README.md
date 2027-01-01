# BMI from a face

The final project for Machine Learning II: estimate body mass index from an uploaded photo or a webcam.

It is a class project, not a medical tool. On its test set it was off by about 5 BMI points on average, and explained under half of the variation. About 9 in 10 of the faces it learned from were labelled white, so expect worse for other people. The race, gender and age it uses as inputs are a network's guesses.

## Run it

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and every pinned package, and Node 22 for the phone app's checks.

```sh
make sync
make run                              # the web app
uv run python -m bmi photo.jpg        # one estimate in the terminal
```

The first run downloads the face-embedding weights (107 MB) from GitHub.

On Streamlit Community Cloud, set the entry point to `streamlit_app.py` and pick Python 3.12. It installs from `uv.lock`. The webcam uses a public STUN server, and some networks need a TURN server as well.

## On a phone

The same model also runs as a web page, entirely on the phone, with free hosting on GitHub Pages. See [the phone app](web/README.md).

## How it works

1. dlib finds the face and cuts a 300 pixel aligned copy.
2. FairFace (ResNet34) guesses race, gender and age from that copy.
3. dlib measures eleven distances and ratios between 68 landmarks on it.
4. MTCNN and InceptionResnetV1 (VGGFace2) turn the photo into 512 numbers.
5. XGBoost takes all 535 numbers and returns the estimate.

The order of the inputs is in [features.py](src/bmi/features.py). The measured effect of preparing a photo as training did is in [research 0001](research/0001-serving-matches-training.md).

## The class work

| File | What it was |
|---|---|
| [Final_Model_Train.ipynb](notebooks/Final_Model_Train.ipynb) | Trained the model the app uses |
| [bmi_feature_extraction.ipynb](notebooks/bmi_feature_extraction.ipynb) | Regression on the face measurements alone |
| [xgboost_pipeline.ipynb](notebooks/xgboost_pipeline.ipynb) | Regression on the embedding alone |
| [mlp_approach_with_extended_features.ipynb](notebooks/mlp_approach_with_extended_features.ipynb) | A neural network instead of XGBoost |
| [tensor_model_training.ipynb](notebooks/tensor_model_training.ipynb) | An earlier neural network |
| [Feature extraction](docs/feature-extraction/README.md) | The script that measured the training faces |

The notebooks need the photos and labels, which are not in this repository.

## Working on it

`make hooks` once, then `make verify` before you call a change done. Agents start at [AGENTS.md](AGENTS.md). The rules that settle choices are in [PRINCIPLES.md](PRINCIPLES.md), and the measures of success in [goals.toml](goals.toml).

This project runs on the coding factory from the private `workstation` repository, cloned beside it. Without it, the Claude Code hooks say they are off, and everything above still works.

Continuous integration is written in [ci/verify.yml](ci/verify.yml). To turn it on, move it to `.github/workflows/`.
