# TrustScan

**An on-device chest X-ray classifier that knows when to say "I'm not sure."**

> ⚠️ Research and learning project. **Not a medical device. Not for clinical use.**

TrustScan classifies paediatric chest X-rays as *Normal* or *Pneumonia*. It runs fully offline on Android and iOS, and adds three trust features:

1. **Calibrated confidence:** temperature scaling, so a confidence of 90% means the model is right about 90% of the time.
2. **Selective prediction:** below a confidence threshold, the app refuses to answer and says *"Not confident: refer to a clinician."*
3. **Heatmaps (CAM):** shows which regions of the X-ray drove the decision.

It grew out of my undergraduate thesis, HandyBot, a retrieval-augmented chatbot that falls back to a safe answer when the handbook doesn't support a response. TrustScan asks the same question for images: *can a model tell when it shouldn't answer?*

<p align="center">
  <img src="docs/app_confident.png" width="260" alt="Confident answer with heatmap">
  &nbsp;&nbsp;
  <img src="docs/app_refused.png" width="260" alt="Not confident: refer to a clinician">
</p>

*Left: a pneumonia X-ray answered at 99.8% confidence. Right: a normal X-ray the model refused (best guess 63.7%, below the 64.1% threshold). Note the heatmap in the top-right corner, outside the lungs.*

## Results (PneumoniaMNIST test set, 624 X-rays)

| Metric | Value |
|---|---|
| Accuracy | 90.4% |
| AUC | 0.986 |
| Sensitivity (pneumonia caught) / Specificity (normal cleared) | 99.0% / 76.1% |
| Expected Calibration Error | 0.036 (fitted temperature T = 1.0, so no change) |
| Coverage at threshold 0.64 (share of X-rays answered) | 92.8% |
| Accuracy on answered X-rays | 93.1% |
| Accuracy on referred X-rays | 55.6% |
| Model size (TFLite, float16) | 1.9 MB |
| Inference time | about 180 ms (iPhone 16 simulator on an Intel Mac, debug build); not yet measured on a real phone |

The threshold was chosen on the **validation** set to target 97% accuracy on answered cases, then reported on the test set. On the test set it reached 93.1%, not 97% (see below). The TFLite model gives the same answers as the notebook on 50 of 50 test images (largest probability gap 0.009).

![Reliability diagram](docs/reliability.png) ![Accuracy vs coverage](docs/coverage.png)

![CAM heatmaps on test X-rays](docs/heatmaps.png)

## What I found

- **Refusing works, but the target slipped.** The 7% of X-rays the model refused were hard cases: it would have been right on only 56% of them, against 93% on the ones it answered. But the threshold that gave 97% accuracy on the validation set gave 93% on the test set. A threshold tuned on one split does not transfer perfectly to another.
- **Normal X-rays are the hard class.** It catches 99% of pneumonia cases but clears only 76% of normal ones, so most mistakes are false alarms. The first three test X-rays it refused were all normal.
- **Calibration had nothing to fix.** The fitted temperature was 1.0 and the calibration error was already low (0.036). In an earlier low-resolution run (64 px), temperature scaling made calibration *worse* on the test set (0.034 → 0.064), so it should be checked, not assumed.
- **The heatmaps are a warning sign.** On several X-rays the strongest activation is in the image corners or edges, outside the lungs. The model may be using shortcuts (borders, markers, exposure) as well as lung patterns. One normal X-ray was called pneumonia with 96% confidence, a confident mistake that the threshold did not catch.
- **Full fine-tuning over-fitted.** Unfreezing the whole network pushed training accuracy to 97% while validation fell to 85%. Fine-tuning only the top 40 layers with a lower learning rate raised validation accuracy from 91% to 96%.

## How it works

- **Model:** MobileNetV3-Small pretrained on ImageNet, 224×224 input, trained in two stages (classifier only, then the top 40 layers at a low learning rate, kept only if it beats stage 1 on validation), with class weights for the 3:1 class imbalance.
- **Calibration:** a single temperature `T`, fitted on the validation set by minimising negative log-likelihood.
- **Refusal:** answer only if calibrated confidence ≥ threshold.
- **Heatmaps:** Class Activation Mapping (CAM). This needs no gradients, so the heatmap is computed inside the TFLite model on the phone.
- **App:** Flutter + `tflite_flutter`. One `.tflite` file outputs both calibrated probabilities and heatmaps. Thresholds come from `trust_config.json` exported by the notebook, so phone and notebook agree.

## Run it yourself

- **Train:** open [`code/trustscan.ipynb`](https://colab.research.google.com/github/Oladisea/trustscan/blob/main/code/trustscan.ipynb) in Google Colab (GPU runtime) and run all cells. Outputs go to `outputs/`.
- **App:** copy `trustscan.tflite` and `trust_config.json` into `app/assets/`, then run `cd app`, `flutter pub get` and `flutter run`.

## Limitations

- Trained on one public dataset of paediatric X-rays. It will not generalise to adults, other hospitals or phone-camera photos of X-rays without further work.
- Binary task only (Normal vs Pneumonia).
- CAM heatmaps show where the model looked, not *why*; they can look plausible and still be wrong.
- Heatmaps sometimes highlight image corners rather than lungs (possible shortcut learning).
- The refusal threshold was tuned on validation data and gave lower accuracy on test data than targeted (93% vs 97%).

## Data and references

- Dataset: J. Yang et al., "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data*, 2023. PneumoniaMNIST, CC BY 4.0.
- Original images: D. S. Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning," *Cell*, 2018.
- C. Guo et al., "On Calibration of Modern Neural Networks," ICML 2017.
- Y. Geifman and R. El-Yaniv, "Selective Classification for Deep Neural Networks," NeurIPS 2017.
- B. Zhou et al., "Learning Deep Features for Discriminative Localization," CVPR 2016.

## Author

Tosin Emmanuel Oladokun · B.Sc. Computer Science (First Class), University of Ibadan · [GitHub](https://github.com/Oladisea) · [LinkedIn](https://www.linkedin.com/in/tosin-oladokun-692529232)

## License

Code: MIT (see `LICENSE`). Dataset: PneumoniaMNIST, CC BY 4.0.
