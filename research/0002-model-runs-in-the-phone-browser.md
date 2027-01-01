# 0002: Can the whole model run inside the phone's browser?

Date: 2026-12-31

Verdict: adopt

It meets both bars in a desktop browser. It has not been tried on an iPhone.

Cites: P1, P3, P4, G1

## Question

Can a web page on free static hosting give the same estimate as the Python app, on the device, with no server?

## Experiment

Written before anything ran. The same images go through the Python pipeline and through the browser code. It means no if the mean absolute difference between the two estimates is above 0.5 BMI points, or the page must download more than 250 MB.

## Result

dlib compiles to WebAssembly, the networks run in ONNX Runtime Web, and the XGBoost trees are read from the same JSON file. The page downloads about 205 MB.

| Images | Mean difference | 95th percentile | Largest |
|---|---|---|---|
| 200 training-set faces, 300 px, 16-bit weights | 0.072 | 0.41 | 1.16 |
| 200 training-set faces, 300 px, 8-bit weights | 0.57 | 1.56 | 2.60 |
| 40 of those enlarged to 3000 px, 16-bit weights | 0.072 | 0.43 | 0.53 |

8-bit weights fail, so the page ships 16-bit ones. Compare again with `uv run python web/tools/compare.py FOLDER`.

Three things had to be matched:

- PyTorch does MTCNN's box arithmetic in 32 bits.
- NumPy's final suppression keeps the last of equal scores. Which boxes count as equal neighbours depends on how NumPy sorts on that CPU, so 1 face in 200 still gets another box than Python gives it.
- MTCNN's answer moves with the size of the photo. The first page shrank large photos to 1600 px and Python did not. On 100 faces enlarged to 3000 px, shrinking changed Python's own estimate by 0.85 points on average. Both now shrink to 1600 px before MTCNN. Photos that size or smaller are prepared as before, so the measurements in 0001 stand.

No photo of known BMI is larger than 300 px here, so this does not say which size is more accurate.

In headless Chromium with an iPhone 14 viewport, on a desktop CPU: a 12-megapixel photo took about 3 seconds, the renderer peaked near 1.1 GB, the page worked offline after one visit, and it made no request to another site. Keeping the weights in 16 bits until each layer runs saved about 280 MB in Node.

## What would change this

A measurement on an iPhone. Safari may close a tab that uses this much memory, and it has not been run. If it does, the next step is to run the two large networks one at a time in workers that are closed after use.
