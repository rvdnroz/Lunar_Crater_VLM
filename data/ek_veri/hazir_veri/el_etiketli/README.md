---
license: cc-by-4.0
task_categories:
- object-detection
language:
- en
tags:
- moon
- lunar
- craters
- lro
- remote-sensing
- yolo
pretty_name: Lunar crater detection - hand-labelled LRO images (Del Prete)
size_categories:
- n<1K
---

# Lunar crater detection: hand-labelled LRO images (YOLO format)

Hand-drawn crater boxes on 512 x 512 px LRO images, converted to Ultralytics YOLO format (single class `0 krater`, "crater"). This is a re-packaging of "LRO Craters (COCO)" by Roberto Del Prete.

## Contents
| Split | Images | Boxes |
|---|---|---|
| train | 538 | 9,110 |
| val | 229 | 3,397 |

About 16 boxes per image on average. There is **no test split**. Files: `images/`, `labels/`, `data.yaml`, `meta.jsonl`.

## Honest limits
- Small set (767 images). Because boxes were drawn by hand, very small craters may not always be labelled.
- Image scale (m/px) and coordinates are not given in the source record, so the splits could not be separated geographically. The split is the original authors' train/val division.
- Neighbouring frames from the same region may fall into both splits (the source does not say). Metrics on the val split can therefore be optimistic.
- The source record does not state which LROC product the images were cut from.

## Source, licence and credit
- Source: "LRO Craters (COCO)", Roberto Del Prete (University of Naples Federico II), Zenodo, DOI 10.5281/zenodo.10807399, version v4 (12 March 2024), licence CC BY 4.0 (read on the Zenodo record, 12 Nov 2026). Labels were drawn by the author with the VGG Image Annotator (per the COCO file header); here box = COCO `bbox`.
- Images: NASA Lunar Reconnaissance Orbiter Camera (LROC); NASA/GSFC/Arizona State University imagery is public domain.
- Changes: COCO boxes converted to YOLO format; images were not re-encoded.
- The author and NASA do not endorse this re-packaging. Released under CC BY 4.0, the same licence as the source: please credit Del Prete (doi:10.5281/zenodo.10807399).
