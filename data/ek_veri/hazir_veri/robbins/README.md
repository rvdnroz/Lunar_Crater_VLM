---
license: cc0-1.0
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
pretty_name: Lunar crater detection - real LRO WAC tiles with Robbins 2018 labels
size_categories:
- 1K<n<10K
---

# Lunar crater detection: real LRO WAC orbital tiles + Robbins (2018) crater catalogue

A single-class (crater) object-detection set in Ultralytics YOLO format. The images are real spacecraft data (LRO Wide Angle Camera global mosaic); the boxes are generated automatically from a scientific crater catalogue. Nothing here is synthetic.

This set is **based on the Lunar Crater Database (Robbins 2018)**: box positions and sizes are derived from the catalogue's latitude, longitude and diameter columns only.

## Contents
| Split | Tiles | Boxes | Tiles without any box |
|---|---|---|---|
| train | 2,100 | 86,224 | 51 |
| val | 450 | 17,978 | 3 |
| test | 450 | 17,012 | 15 |

- Tiles: 640 x 640 px, 100 m/px (64 km x 64 km), grayscale JPEG (quality 92).
- Coverage: |latitude| <= 45 degrees. Each tile uses a local projection (x = R * dlon * cos(lat), y = R * dlat) so crater circles are not distorted.
- Boxes: the catalogue's circular diameter becomes a square box; diameters 20-300 px (2-30 km). Craters crossing a tile edge are kept (clipped) when at least 60% of the crater is visible.
- Split by **longitude band**, not randomly: val 40-70 E and 220-250 E; test 100-130 E and 280-310 E; everything else is train (1 degree buffer between bands). Tiles do not overlap each other.
- Files: `images/`, `labels/`, `data.yaml`, `meta.jsonl` (tile centre, source, licence per tile), `NOTICE.md`. Class: `0 krater` ("crater").

## Reference result (single baseline, released separately as a model)
A YOLO11s model trained on this set (60 epochs, 640 px) scores, with the released weights: val mAP50 0.755 / mAP50-95 0.501 (P 0.715, R 0.659); test mAP50 0.788 / mAP50-95 0.531 (P 0.731, R 0.697), where the test bands were never seen in training.

## Honest limits
- Label completeness is only about 2 km and above. Craters below 2 km are clearly visible in the imagery but **unlabelled**; a model that finds them is scored as a false positive, so reported precision and mAP are capped low.
- Craters larger than 30 km (300 px) are not labelled; large basins that do not fit a tile may be clipped or missing.
- The catalogue marks the same crater at several degradation levels; very old, faint craters (box present, hard to see) and overlapping craters occur. Labels were generated automatically from the catalogue, not drawn by hand.
- The WAC global mosaic has varying illumination; there are north-south and east-west differences. Tiles come from NASA Trek WMTS z8 tiles (about 83 m/px native, resampled to 100 m/px). High latitudes (> 45 degrees) are excluded; no Mars.
- Visual check: 20 random tiles and 3 well-known craters were inspected and the boxes sit on the craters.
- Ortho-projected (nadir) data: not suitable for rover-perspective scenes.

## Sources, licence and credit
- Images: LROC WAC global mosaic. Credit: NASA/GSFC/Arizona State University. Public domain per USGS Astropedia ("public domain; please cite authors"). Retrieved as tiles from NASA Trek.
- Labels: based on the Lunar Crater Database (Robbins 2018). Robbins, S. J. (2019). A new global database of lunar impact craters >1-2 km: 1. Crater locations and sizes, comparisons with published databases, and global analysis. *Journal of Geophysical Research: Planets*, 124, 871-892. doi:10.1029/2018JE005592. Data: USGS Astropedia / NASA PDS (https://astrogeology.usgs.gov/search/map/moon_crater_database_v1_robbins). The catalogue is public domain (NASA-funded); the author confirmed in writing on 18 Nov 2026 that derived products and model weights may be published.
- The catalogue's author, USGS, NASA and ASU did not take part in making this set and do not endorse it.
- This derived set is released under CC0 1.0; please still cite Robbins (2019) and credit the image source.

## Usage
```python
from ultralytics import YOLO
model = YOLO("yolo11s.pt")
model.train(data="data.yaml", imgsz=640, epochs=60)
```
