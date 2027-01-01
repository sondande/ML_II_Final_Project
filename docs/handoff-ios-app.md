# Handoff: an iPhone app with an LLM that runs on the phone

Written 2027-01-01 for the next session, which runs on a Mac. Nothing of the iPhone app exists yet.

## Goal

Show a language model running entirely on a phone, in an app the owner ships. iPhone first, Android later.

## Where things stand

- The BMI estimate runs as a web page on GitHub Pages: <https://sondande.github.io/ML_II_Final_Project/>. The owner reports that the site works well. No speed or memory measurement on an iPhone is recorded ([research 0002](../research/0002-model-runs-in-the-phone-browser.md)).
- The BMI model is not a language model. It is vision networks and XGBoost, so the app needs a language model added.
- Target phone: iPhone 17 Pro Max. The owner has an active Apple developer account and a Mac that has built apps.

## Decided

- Web pages are hosted on GitHub.
- Test and release in the most cost-effective way: TestFlight, then the App Store, with nothing paid beyond the developer account without asking.

## Proposed, not yet confirmed by the owner

- A new repository for the app, so this class project stays small.
- Gemma on [LiteRT-LM](https://developers.google.com/edge/litert-lm/overview), which also runs on Android. Its Swift API was an early preview when checked. MLX Swift is the fallback. Apple's [Foundation Models](https://developer.apple.com/foundation-models-framework/) is the smallest to add, but ships no model of your own.
- The language model explains the BMI number and how far off it can be. It gives no health advice and no comment on anyone's body.

## First step: a trial, before the app

Write what would count as failure before running anything, and agree it with the owner. A starting point: on the iPhone 17 Pro Max the model fails to load, iOS ends the app for memory, or an answer is too slow to read along with. Record tokens per second, peak memory, download size and the model's licence terms.

## After the trial

1. Decide how the BMI estimate gets into the app: show the web page inside it (less work, same code), or convert the networks to Core ML and port the preparation steps. A port must match Python within 0.5 BMI points on average: see `web/tools/compare.py`.
2. Check the licence of each model file before any tester gets the app. As far as known, the dlib landmark model's training data excludes commercial use.
3. Upload to TestFlight only after the owner says so.

## Start the session with

```text
Read docs/handoff-ios-app.md in github.com/sondande/ML_II_Final_Project and follow it.
Start with the trial. Ask me before creating a repository or uploading anything.
```
