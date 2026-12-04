"""Export yolov8n.pt and yolov8n-pose.pt to NCNN format (imgsz=320) for Raspberry Pi 4B."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


def export_models(
    det_path: str = "yolov8n.pt",
    pose_path: str = "yolov8n-pose.pt",
    imgsz: int = 320,
) -> list[str]:
    from ultralytics import YOLO

    exported: list[str] = []
    for weights in (det_path, pose_path):
        print(f"[EXPORT] Loading {weights} ...")
        model = YOLO(weights)
        out = model.export(format="ncnn", imgsz=int(imgsz))
        out_str = str(out or (Path(weights).parent / f"{Path(weights).stem}_ncnn_model"))
        print(f"[EXPORT] Done -> {out_str}")
        exported.append(out_str)
    return exported


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export YOLOv8n detection & pose models to NCNN for Raspberry Pi 4B."
    )
    parser.add_argument("--det", default="yolov8n.pt", help="Detection model .pt path")
    parser.add_argument("--pose", default="yolov8n-pose.pt", help="Pose model .pt path")
    parser.add_argument("--imgsz", type=int, default=320, help="Export image size (default: 320)")
    args = parser.parse_args(argv)
    export_models(det_path=args.det, pose_path=args.pose, imgsz=args.imgsz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
