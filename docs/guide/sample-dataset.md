# The sample dataset

A minimal example is provided: aligning sections to the Allen Brain Atlas CCFv3 and counting the cells by region in some experimental tissue. It is the quickest way to see every step once before running your own images.

Download the sample dataset and unzip it:

https://storage.googleapis.com/belljar_updates/belljar-sample.zip

All the folders have been created for you, and the sample images have been preprocessed.

## 1. Detect the cells

Run [cell detection](cell-detection.md) on the images in the `Cell Images` folder of `belljar-sample`.

- Input: the folder that holds the images, `belljar-sample/Cell Images`
- Output: a folder for the detections, `belljar-sample/Detections`

## 2. Align the sections

Run [alignment](align.md) on the images in the `DAPI images` folder. A predictor network evaluates the tissue and suggests the best fitting atlas sections; afterwards you fine-tune these predictions to match your tissue.

- Input: `belljar-sample/DAPI images`
- Output: `belljar-sample/Alignment`

The sample data is the left half of a section as the image shows it, so choose the left half. For your own data, choose what each image shows: a whole section, or the half on the left or on the right.

## 3. Count the cells

Run [count](count.md) to obtain the cell counts by region for the brain.

- Predictions: `belljar-sample/Detections`
- Annotations: `belljar-sample/Alignment`, or the folder of your adjustments if you made any
- Output: `belljar-sample/Counts`

The result, `count_results.csv`, is written to the output folder. Compare the counts against the bounding box images of the detections and the map images of the alignment.
