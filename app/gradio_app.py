"""Interactive demo: upload an MRI slice, see YOLO detection + SAM2 mask overlay.

Run locally with:  python app/gradio_app.py
Or via Docker:      docker build -t tumorseg . && docker run -p 7860:7860 tumorseg
"""

from __future__ import annotations

import logging

import gradio as gr
import numpy as np

from tumorseg.config import PipelineConfig
from tumorseg.logging_config import configure_logging
from tumorseg.models.detector import YoloDetector
from tumorseg.models.segmenter import Sam2Segmenter
from tumorseg.pipeline import TumorSegmentationPipeline
from tumorseg.visualize import overlay_findings

logger = logging.getLogger(__name__)

_pipeline: TumorSegmentationPipeline | None = None


def _get_pipeline() -> TumorSegmentationPipeline:
    global _pipeline
    if _pipeline is None:
        config = PipelineConfig.from_yaml("configs/default.yaml")
        detector = YoloDetector(config.detector, config.data.class_names)
        segmenter = Sam2Segmenter(config.segmenter)
        _pipeline = TumorSegmentationPipeline(detector, segmenter)
    return _pipeline


def predict(image: np.ndarray) -> tuple[np.ndarray, str]:
    if image is None:
        return None, "Upload an image to begin."

    pipeline = _get_pipeline()
    findings = pipeline.run(image)

    if not findings:
        return image, "No tumor regions detected above the confidence threshold."

    overlay = overlay_findings(image, findings)
    summary_lines = [
        f"- {f.detection.class_name}: confidence {f.detection.confidence:.2f}, "
        f"mask score {f.segmentation.score:.2f}"
        for f in findings
    ]
    return overlay, "\n".join(summary_lines)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Brain Tumor Detection + Segmentation") as demo:
        gr.Markdown(
            "# Brain Tumor Detection + Segmentation\n"
            "YOLO detects candidate tumor regions; SAM2 refines each detection "
            "into a precise segmentation mask. Upload an MRI slice to try it."
        )
        with gr.Row():
            input_image = gr.Image(label="MRI slice", type="numpy")
            output_image = gr.Image(label="Detections + masks", type="numpy")
        summary = gr.Textbox(label="Findings", lines=5)
        run_button = gr.Button("Analyze", variant="primary")
        run_button.click(fn=predict, inputs=input_image, outputs=[output_image, summary])
    return demo


if __name__ == "__main__":
    configure_logging()
    build_demo().launch(server_name="0.0.0.0", server_port=7860)
