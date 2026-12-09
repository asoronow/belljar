# Cell detection

Cell detection finds cells (cell bodies) in flattened, single-plane tissue sections. The detector was trained on fluorescently labelled cell bodies traced by a G-deleted engineered rabies tracer. It can also be used on multi-channel images, to get co-localization data in the detection step.

## Input

Preprocessed images with the cells to detect, named and ordered as described in [Getting started](getting-started.md#naming-and-ordering-your-images).

For multi-channel detection, prepare the images as multi-channel TIFFs in which each channel is a separate signal channel with cell bodies you wish to count.

## Options

| Option | What it does |
| --- | --- |
| Multichannel | Detects in every channel of multi-channel TIFFs. |
| Custom model | A YOLOv8 model of your own to use in place of the detector. |
| Tile size | The size of the tiles an image is cut into for detection. |
| Confidence threshold | How confident the detector must be of a cell for it to be kept. |

## Output

- Detection point maps, for use with traditional segmentation analysis tools
- Bounding box images, to verify the detections
- Raw predictions, which [count](count.md) reads

## How long it takes

Expect large images, over 1 GB, to take a long time to process even with single-pass object detection.
