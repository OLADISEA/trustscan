# %% [markdown]
# # TrustScan: a chest X-ray classifier that knows when to say "I'm not sure"
#
# Run this in Google Colab, top to bottom, one cell at a time.
# Before you start: Runtime -> Change runtime type -> GPU (T4).
#
# Dataset: PneumoniaMNIST (MedMNIST+), CC BY 4.0. 5,856 paediatric chest X-rays:
# 4,708 train / 524 validation / 624 test. Label 0 = normal, 1 = pneumonia.
# This is a research demo, NOT a medical device.

# %%
# Cell 1. Install (Colab already has TensorFlow).
# In Colab, run this line WITH the "!" at the start:
# !pip install -q medmnist

# %%
# Cell 2. Settings. Change these, nothing else, unless a step tells you to.
import os, json, random
import numpy as np
import tensorflow as tf
import keras
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, confusion_matrix

SIZE = 224            # image size: 64, 128 or 224 (224 gives the nicest heatmaps)
BATCH = 64            # lower to 32 if Colab says "out of memory"
EPOCHS_HEAD = 10      # stage 1: train only the new top layer
EPOCHS_FINE = 10      # stage 2: gently fine-tune the top of the network
FINE_TUNE_LAYERS = 40 # how many of the last layers stage 2 may change
QUICK_TEST = False    # True = tiny run just to check the code works (1-2 minutes)
OUT = "outputs"       # everything you need for GitHub and the app is saved here
CLASS_NAMES = ["Normal", "Pneumonia"]

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
os.makedirs(OUT, exist_ok=True)
print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))

# %%
# Cell 3. Load the data (official train / val / test splits).
from medmnist import PneumoniaMNIST

import time

def load(split):
    # The dataset host (Zenodo) is sometimes busy and returns "HTTP Error 500".
    # Retry a few times before giving up.
    for attempt in range(6):
        try:
            ds = PneumoniaMNIST(split=split, download=True, size=SIZE)
            break
        except RuntimeError:
            print(f"Download failed (Zenodo busy). Retrying in 60 s... ({attempt + 1}/6)")
            time.sleep(60)
    else:
        raise RuntimeError("Zenodo is down right now. Try again later.")
    x = ds.imgs                      # (N, SIZE, SIZE) greyscale, 0-255
    y = ds.labels.reshape(-1).astype("int64")
    if x.ndim == 3:
        x = np.repeat(x[..., None], 3, axis=-1)   # 3 channels for an ImageNet model
    return x.astype("uint8"), y                   # uint8 saves memory; converted to float later

x_train, y_train = load("train")
x_val, y_val = load("val")
x_test, y_test = load("test")
if QUICK_TEST:
    x_train, y_train = x_train[:256], y_train[:256]
    x_val, y_val = x_val[:128], y_val[:128]
    x_test, y_test = x_test[:128], y_test[:128]
    EPOCHS_HEAD, EPOCHS_FINE = 1, 1

print("train", x_train.shape, "val", x_val.shape, "test", x_test.shape)
print("pneumonia share in train: %.2f" % y_train.mean())

# Look at a few images (screenshot this for your README).
fig, axes = plt.subplots(1, 6, figsize=(14, 3))
for ax, i in zip(axes, range(6)):
    ax.imshow(x_train[i].astype("uint8")); ax.set_title(CLASS_NAMES[y_train[i]]); ax.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/samples.png", dpi=120); plt.show()

# %%
# Cell 4. Input pipeline with light augmentation.
# No horizontal flips: they put the heart on the wrong side of a chest X-ray.
augment = keras.Sequential([
    keras.layers.RandomRotation(0.03),
    keras.layers.RandomZoom(0.08),
    keras.layers.RandomTranslation(0.05, 0.05),
], name="augment")

def make_ds(x, y, training):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=SEED)
    ds = ds.batch(BATCH).map(lambda a, b: (tf.cast(a, tf.float32), b))
    if training:
        ds = ds.map(lambda a, b: (augment(a, training=True), b),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

train_ds = make_ds(x_train, y_train, True)
val_ds = make_ds(x_val, y_val, False)

# Pneumonia images outnumber normal ones about 3 to 1, so weight the classes.
counts = np.bincount(y_train, minlength=2)
class_weight = {i: len(y_train) / (2.0 * counts[i]) for i in range(2)}
print("class weights:", class_weight)

# %%
# Cell 5. Model: MobileNetV3-Small (small enough for a phone) + one Dense layer.
# Global pooling followed directly by Dense is what lets us draw a heatmap (CAM) later,
# both here and on the phone.
base = keras.applications.MobileNetV3Small(
    input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet",
    include_preprocessing=True)          # expects pixels in 0-255, which is what we give it
inputs = keras.Input((SIZE, SIZE, 3))
fmap = base(inputs, training=False)   # feature maps (7x7x576 at SIZE=224); training=False keeps BatchNorm frozen
pooled = keras.layers.GlobalAveragePooling2D()(fmap)
pooled = keras.layers.Dropout(0.3)(pooled)
logits = keras.layers.Dense(2, name="classifier")(pooled) # raw scores; softmax comes later
model = keras.Model(inputs, logits)
feat_model = keras.Model(inputs, [fmap, logits])           # same layers, also returns feature maps

loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

# Stage 1: freeze the pretrained network, train only the classifier.
base.trainable = False
model.compile(keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
stop1 = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD,
          class_weight=class_weight, callbacks=[stop1])
model.save_weights(f"{OUT}/stage1.weights.h5")
stage1_val_loss = model.evaluate(val_ds, verbose=0)[0]

# Stage 2: gently fine-tune only the top of the network (small learning rate).
# On this dataset, fine-tuning everything over-fits: training accuracy rises while
# validation accuracy falls. So we keep the fine-tuned model ONLY if it beats stage 1.
base.trainable = True
for layer in base.layers[:-FINE_TUNE_LAYERS]:
    layer.trainable = False
model.compile(keras.optimizers.Adam(1e-5), loss, metrics=["accuracy"])
stop2 = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE,
          class_weight=class_weight, callbacks=[stop2])
stage2_val_loss = model.evaluate(val_ds, verbose=0)[0]
if stage2_val_loss < stage1_val_loss:
    print(f"Keeping the fine-tuned model (val loss {stage2_val_loss:.3f} < {stage1_val_loss:.3f})")
else:
    print(f"Fine-tuning did not help (val loss {stage2_val_loss:.3f} vs {stage1_val_loss:.3f}): keeping stage 1")
    model.load_weights(f"{OUT}/stage1.weights.h5")
model.save(f"{OUT}/trustscan.keras")

# %%
# Cell 6. Basic evaluation on the TEST set (only look at test results here, never tune on them).
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def predict_logits(x):
    return model.predict(x.astype("float32"), batch_size=BATCH, verbose=0)

val_logits = predict_logits(x_val)
test_logits = predict_logits(x_test)
p_test = softmax(test_logits)
pred = p_test.argmax(1)

tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
results = {
    "test_accuracy": float((pred == y_test).mean()),
    "test_auc": float(roc_auc_score(y_test, p_test[:, 1])) if len(set(y_test)) > 1 else None,
    "sensitivity (pneumonia caught)": float(tp / max(tp + fn, 1)),
    "specificity (normal correctly cleared)": float(tn / max(tn + fp, 1)),
}
print(json.dumps(results, indent=2))

# %%
# Cell 7. TRUST FEATURE 1: calibration (does "90% sure" really mean right 90% of the time?).
def ece(probs, labels, bins=15):
    """Expected Calibration Error: average gap between confidence and accuracy."""
    conf = probs.max(1); correct = (probs.argmax(1) == labels)
    edges = np.linspace(0, 1, bins + 1); total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)

def nll(probs, labels):
    return float(-np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean())

# Temperature scaling: find T on the VALIDATION set that makes probabilities honest.
temps = np.linspace(0.5, 5.0, 91)
T = float(temps[np.argmin([nll(softmax(val_logits / t), y_val) for t in temps])])
p_test_cal = softmax(test_logits / T)
results["temperature"] = T
results["ece_before"] = ece(p_test, y_test)
results["ece_after"] = ece(p_test_cal, y_test)
print("T = %.2f | ECE before %.3f -> after %.3f" % (T, results["ece_before"], results["ece_after"]))

def reliability_plot(probs, labels, title, ax, bins=10):
    conf = probs.max(1); correct = (probs.argmax(1) == labels)
    edges = np.linspace(0, 1, bins + 1); mids, accs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            mids.append((lo + hi) / 2); accs.append(correct[m].mean())
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfectly honest")
    ax.bar(mids, accs, width=1 / bins, alpha=0.7, edgecolor="black", label="model")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title(title); ax.legend()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
reliability_plot(p_test, y_test, "Before calibration", axes[0])
reliability_plot(p_test_cal, y_test, f"After temperature scaling (T={T:.2f})", axes[1])
plt.tight_layout(); plt.savefig(f"{OUT}/reliability.png", dpi=120); plt.show()

# %%
# Cell 8. TRUST FEATURE 2: "I'm not sure" (selective prediction), like HandyBot's fallback.
# The model only answers when its calibrated confidence is above a threshold;
# otherwise it says "Not confident: refer to a clinician".
TARGET_ACC = 0.97    # accuracy we want on the cases the model DOES answer

def coverage_curve(probs, labels):
    conf = probs.max(1); correct = (probs.argmax(1) == labels)
    order = np.argsort(-conf)
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    coverage = np.arange(1, len(order) + 1) / len(order)
    return coverage, cum_acc, conf[order]

# Choose the threshold on VALIDATION, then report it honestly on TEST.
p_val_cal = softmax(val_logits / T)
cov, acc, conf_sorted = coverage_curve(p_val_cal, y_val)
ok = np.where(acc >= TARGET_ACC)[0]
threshold = float(conf_sorted[ok.max()]) if len(ok) else 0.99
answered = p_test_cal.max(1) >= threshold
results["threshold"] = threshold
results["test_coverage (share answered)"] = float(answered.mean())
results["test_accuracy_when_answering"] = float((pred[answered] == y_test[answered]).mean()) if answered.any() else None
results["test_accuracy_on_referred"] = float((pred[~answered] == y_test[~answered]).mean()) if (~answered).any() else None
print(json.dumps(results, indent=2))

cov_t, acc_t, _ = coverage_curve(p_test_cal, y_test)
plt.figure(figsize=(5, 4))
plt.plot(cov_t, acc_t)
plt.axvline(answered.mean(), ls="--", color="grey", label=f"threshold {threshold:.2f}")
plt.xlabel("coverage (share of X-rays the model answers)"); plt.ylabel("accuracy on answered")
plt.title("Accuracy vs coverage (test)"); plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT}/coverage.png", dpi=120); plt.show()

# %%
# Cell 9. TRUST FEATURE 3: heatmaps (which parts of the X-ray drove the decision).
# CAM = feature maps x classifier weights. No gradients needed, so it also runs on the phone.
W = model.get_layer("classifier").get_weights()[0]       # (channels, 2)

def cam_for(img, cls):
    fm, _ = feat_model.predict(img[None].astype("float32"), verbose=0)
    cam = np.maximum(fm[0] @ W[:, cls], 0)
    cam = cam / (cam.max() + 1e-8)
    return tf.image.resize(cam[..., None], (SIZE, SIZE)).numpy()[..., 0]

idx = list(range(min(8, len(x_test))))
fig, axes = plt.subplots(2, len(idx), figsize=(2.2 * len(idx), 5))
for j, i in enumerate(idx):
    c = int(pred[i]); heat = cam_for(x_test[i], c); conf = p_test_cal[i].max()
    axes[0, j].imshow(x_test[i].astype("uint8")); axes[0, j].axis("off")
    axes[0, j].set_title(f"true: {CLASS_NAMES[y_test[i]]}", fontsize=8)
    axes[1, j].imshow(x_test[i].astype("uint8")); axes[1, j].imshow(heat, cmap="jet", alpha=0.4)
    tag = "" if conf >= threshold else " (refer)"
    axes[1, j].set_title(f"{CLASS_NAMES[c]} {conf:.0%}{tag}", fontsize=8); axes[1, j].axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/heatmaps.png", dpi=120); plt.show()

# %%
# Cell 10. Export for the phone: one TFLite file with two outputs,
# calibrated probabilities and CAM heatmaps. Temperature is built in.
T_const = float(T)
probs_out = keras.layers.Activation("softmax", name="probs")(
    keras.layers.Rescaling(1.0 / T_const)(logits))
cam_out = keras.layers.Conv2D(2, 1, use_bias=False, activation="relu", name="cam")(fmap)
export_model = keras.Model(inputs, [probs_out, cam_out])
export_model.get_layer("cam").set_weights([W.reshape(1, 1, *W.shape)])  # CAM = 1x1 conv with classifier weights

# Saving prints a LONG list of "TensorSpec" lines. That is normal, not an error.
export_model.export(f"{OUT}/saved_model")                  # save first, then convert (most reliable route)
converter = tf.lite.TFLiteConverter.from_saved_model(f"{OUT}/saved_model")
converter.optimizations = [tf.lite.Optimize.DEFAULT]       # float16 weights: about half the size
converter.target_spec.supported_types = [tf.float16]
tflite_bytes = converter.convert()
open(f"{OUT}/trustscan.tflite", "wb").write(tflite_bytes)
print("TFLite size: %.1f MB" % (len(tflite_bytes) / 1e6))

# The app reads these settings, so the phone uses the same threshold as this notebook.
config = {"input_size": SIZE, "class_names": CLASS_NAMES, "temperature": T,
          "threshold": threshold,
          "input": "float32 [1, SIZE, SIZE, 3], pixels 0-255, greyscale copied to 3 channels",
          "outputs": "probs [1, 2] (already calibrated); cam [1, h, w, 2] (heatmap per class)"}
json.dump(config, open(f"{OUT}/trust_config.json", "w"), indent=2)
json.dump(results, open(f"{OUT}/results.json", "w"), indent=2)

# %%
# Cell 11. Check the TFLite file gives the same answers as the notebook.
interp = tf.lite.Interpreter(model_content=tflite_bytes)
interp.allocate_tensors()
inp = interp.get_input_details()[0]
outs = interp.get_output_details()
probs_idx = [o["index"] for o in outs if len(o["shape"]) == 2][0]
cam_idx = [o["index"] for o in outs if len(o["shape"]) == 4][0]
agree = 0; n = min(50, len(x_test)); max_gap = 0.0
for i in range(n):
    interp.set_tensor(inp["index"], x_test[i:i + 1].astype("float32"))
    interp.invoke()
    pr = interp.get_tensor(probs_idx)[0]
    agree += int(pr.argmax() == p_test_cal[i].argmax())
    max_gap = max(max_gap, float(abs(pr - p_test_cal[i]).max()))
print(f"TFLite agrees with the notebook on {agree}/{n} test images (largest probability gap {max_gap:.3f})")
print("cam shape", interp.get_tensor(cam_idx).shape)

# %%
# Cell 12. Save a few TEST X-rays as PNG files to try in the phone app
# (include ones the model refused, so you can screenshot the "refer" screen).
os.makedirs(f"{OUT}/phone_samples", exist_ok=True)
refused = [i for i in range(len(x_test)) if not answered[i]][:3]
confident = [i for i in range(len(x_test)) if answered[i]][:5]
for i in confident + refused:
    tag = "refused" if i in refused else "answered"
    name = f"{OUT}/phone_samples/test{i:03d}_{CLASS_NAMES[y_test[i]].lower()}_{tag}.png"
    plt.imsave(name, x_test[i].astype("uint8"))
print(sorted(os.listdir(f"{OUT}/phone_samples")))

# %%
# Cell 13. Download everything (Colab only): outputs/ has your model, figures and numbers.
# import shutil; shutil.make_archive("trustscan_outputs", "zip", OUT)
# from google.colab import files; files.download("trustscan_outputs.zip")
