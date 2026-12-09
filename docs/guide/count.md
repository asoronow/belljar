# Count

Count takes the raw cell location predictions and the raw annotations, and produces a count of the predicted labelled cells in each region of the experimental brain.

## Input

- The predictions from [cell detection](cell-detection.md)
- The annotations from [alignment](align.md). If you [adjusted](adjust.md) your annotations, use the adjusted ones.

Every image you ran detection on must have been aligned, and the number of aligned images must match the number of images passed in for detection.

## Output

A CSV file, `count_results.csv`, with the counts by section and as totals.

## Other analysis tools

Two further tools exist beside Count. Isolate Regions is experimental and Collate Counts is a legacy tool; neither is for general use.
