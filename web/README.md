# The phone app

A static web page that runs the whole model in the browser. The photo never leaves the device. Why it is built this way, and what was measured, is in [research 0002](../research/0002-model-runs-in-the-phone-browser.md).

Live at <https://sondande.github.io/ML_II_Final_Project/>.

## Host it free on GitHub Pages

1. On GitHub, open the repository's Settings, then Pages.
2. Under Build and deployment, choose Deploy from a branch, pick `main` and the `/ (root)` folder, and save.
3. After a minute or two the app is at `https://<user>.github.io/<repository>/`.

The root folder matters: the page reads the models from `models/`.

## Put it on an iPhone

Open the address in Safari, tap Share, then Add to Home Screen. Use Wi-Fi the first time: it downloads about 205 MB. The Home Screen app keeps its own copy, so it downloads once more there, and then works offline.

## Run it on this machine

```sh
python3 -m http.server 8000
```

Then open `http://localhost:8000/web/`. A phone needs the HTTPS address: browsers check a model's hash only on HTTPS or localhost.

## Where things are

| Path | Holds |
|---|---|
| `js/pipeline.js` | Photo to estimate, mirroring `src/bmi/pipeline.py` |
| `wasm/` | dlib's face functions and how to build them |
| `vendor/` | Built and copied runtime files, see [NOTICE](vendor/NOTICE.md) |
| `tools/export_models.py` | Writes `models/web/` and `assets.json` |
| `tools/compare.py` | Compares this page's answers with Python's |
