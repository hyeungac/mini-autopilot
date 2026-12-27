# Mini AutoPilot

**Can five dashcam frames tell us whether the road bends left, continues straight or bends right?** This project uses lane geometry to label video clips, then trains a two-branch convolutional neural network to predict those labels from images alone.

[Original COMP2211 notebook](COMP2211_PA2_Mini_AutoPilot.ipynb) · [Model](src/model.py) · [Training and evaluation](src/train.py) · [Tests](https://github.com/hyeungac/mini-autopilot/actions/workflows/tests.yml)

![A synthetic road curves right and left alongside the detected lane boundaries, centre line and estimated lateral shift.](assets/lane-demo.gif)

*The animation runs the OpenCV labelling algorithm on synthetic frames. Blue lines trace the detected boundaries and the dashed line marks the fitted centre. The direction comes from the curve geometry. No trained weights are used in this demo.*

## Try it without the course videos

Use Python 3.12. The demo dependencies are separate so you can try the vision pipeline without installing TensorFlow.

```bash
git clone https://github.com/hyeungac/mini-autopilot.git
cd mini-autopilot
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m src.demo
```

Open [the example animation](assets/lane-demo.gif) or view your new copy in `artifacts/lane-demo.gif`.

<details>
<summary>Run the demo with Docker</summary>

From the repository root, run these commands to write the GIF to a local directory.

```bash
docker build -t mini-autopilot .
docker run --rm -v "$PWD/artifacts:/app/artifacts" mini-autopilot
```

</details>

## From lane markings to predictions

```mermaid
flowchart LR
    V[Dashcam video] --> F[Sampled frames]
    F --> L[Fit lane curves]
    L --> Y[Direction labels]
    F --> W[Five-frame windows]
    W --> S[2D CNN on last frame]
    W --> T[3D CNN on full sequence]
    S --> C[Concatenate features]
    T --> C
    C --> P[Three class probabilities]
    P --> E[Training loss]
    Y --> E
```

1. **Find the road.** [Lane detection](src/lane_detection.py) tracks bright markings with sliding windows. Erosion and closing clean the masks before edge detection. Quadratic curves fitted to both boundaries give a centre line and a signed lateral displacement.
2. **Build labelled sequences.** [Preprocessing](src/preprocessing.py) samples every 30th frame and groups five consecutive samples from the same video. The last frame supplies the label. Shifts below −10 pixels mean left, above +10 mean right, and the interval in between means straight.
3. **Combine appearance and motion.** The [Keras model](src/model.py) applies 2D convolutions to the final frame and 3D convolutions to the full sequence. It combines both representations before an eight-unit hidden layer and a three-class softmax. The network accepts five 240 × 320 grayscale frames and has **7,457,475 trainable parameters**.

## What the original experiment showed

The [saved notebook run](COMP2211_PA2_Mini_AutoPilot.ipynb) used four videos and a random 70/30 split of the resulting sequences. After 25 epochs, the model matched the geometry-derived labels on **86.84% of validation sequences**. The final validation loss was 0.273.

![Training and validation accuracy and cross-entropy loss over 25 epochs, plotted from the original notebook log.](assets/notebook-training.png)

Adjacent windows share four of five frames. A random split can therefore put nearly identical examples on both sides. The original evaluation also reused the validation set. The score measures agreement with generated labels under that split. **Accuracy on unseen recordings remains unmeasured.**

The standalone training script separates source videos before building windows, drops examples whose final frame has no usable geometry label, and compares predictions with an always-straight baseline. Per-class precision, recall and a confusion matrix help reveal missed turns. Human-labelled footage would be needed to assess the quality of the generated labels themselves.

## Run tests and train on your own recordings

Install the full environment in the same virtual environment. The tests generate their own inputs.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.notebook_plot
```

The final command regenerates the chart above from saved text outputs without executing the notebook. [GitHub Actions](.github/workflows/tests.yml) runs the tests, renders the demo and checks the Docker image.

For training, provide separate recordings of clearly marked roads. The example paths below are placeholders. Each video needs at least five sampled frames, or 121 frames at the default sampling interval. Keep clips from the same drive on the same side of the split. The script checks for repeated paths and symlinks, but cannot identify renamed copies or related clips.

```bash
python -m src.train \\
  --train data/drive-a.mov data/drive-b.mov \\
  --validation data/drive-c.mov \\
  --epochs 25 --batch-size 6
```

The script writes `model.keras`, `metrics.json`, `history.json` and `evaluation.png` to `artifacts/`. Use `--out` to keep runs separate. Training loads the windows into memory, so start with short clips and lower the batch size if needed. Course footage and weights are excluded.

## Project background

I completed this project for HKUST COMP2211. The course supplied the notebook scaffold, video reader, curvature and direction helpers, visualisation utilities and branching CNN requirements. I implemented lane extraction, quadratic fitting, sequence construction and the Keras model, and trained it on four recordings.

The original notebook remains unchanged. The standalone Python modules add a synthetic demo, video-level validation, evaluation reports and automated tests. The geometry method assumes visible markings and a consistent camera setup. This project classifies recorded footage and does not control a vehicle.
