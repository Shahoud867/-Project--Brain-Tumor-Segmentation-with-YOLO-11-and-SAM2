# Model weights & checkpoints

Weights are not committed to this repository (see `.gitignore`) — download them separately.

## YOLO detector

`configs/default.yaml`'s `detector.weights: yolov8n.pt` is downloaded automatically by
`ultralytics` on first use. To use a fine-tuned checkpoint from a training run, point
`detector.weights` at the path Ultralytics wrote it to, e.g. `runs/detect/tumor_yolo/weights/best.pt`.

## SAM2 segmenter

1. Install the `sam2` package: `pip install -e ".[sam2]"`
2. Download a checkpoint and its matching model config from the
   [official SAM2 repo](https://github.com/facebookresearch/sam2#getting-started), e.g.:

   ```bash
   wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
   ```

3. Set `segmenter.checkpoint` and `segmenter.model_config` in your config file to match the
   downloaded checkpoint and its corresponding `sam2_hiera_*.yaml`.

## Dataset

The original 5-class tumor-detection dataset ("Tumor Detection.v8i.yolov11") was exported
from Roboflow. If you have access to the same or an equivalent export, use
`tumorseg.data.download.download_dataset()` (or the Roboflow API directly) to fetch it
programmatically instead of uploading it by hand — see
[`src/tumorseg/data/download.py`](../src/tumorseg/data/download.py).
