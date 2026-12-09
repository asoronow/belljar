# Getting started

Bell Jar is a tool for neurohistology analysis of the mouse brain. It aligns images of tissue sections to the Allen Brain Atlas CCFv3 (http://atlas.brain-map.org/), detects labelled neurons in the sections, and brings the two together as counts of cells by brain region.

## The tools

The tools come in three groups.

**Preprocessing** prepares images for the steps that follow.

- [Max projection](max-projection.md) flattens z-stacked images into a single plane.
- [Sharpen](sharpen.md) removes blur and illumination artifacts from flat images.

**Prediction** is the main part of Bell Jar.

- [Cell detection](cell-detection.md) finds cell bodies in flattened sections.
- [Estimate](estimate.md) predicts the cut angle and the position of each section in the atlas.
- [Align](align.md) fits the atlas to each section.
- [Adjust](adjust.md) lets you correct an alignment by hand.

**Analysis** turns the predictions into results.

- [Count](count.md) counts the detected cells in each brain region.

If you are new to Bell Jar, run through [the sample dataset](sample-dataset.md) before working on your own images.

## Requirements

- At least 20 GB of disk space
- 32 GB of memory at the minimum, 64 GB recommended
- Intel i5, Apple Silicon, or AMD Ryzen 4th generation
- A GPU with at least 6 GB of VRAM and CUDA 11 support, which is required

## Installation

Releases are published at https://github.com/asoronow/belljar/releases. Download the package for your operating system, decompress it, and run the belljar executable or app.

- For Mac, download the x64 dmg.
- For Windows, download win32-x64.

The folder that holds the executable or app must have no special characters and no spaces in its path.

The guide written for version 10.1.0 gives the installation as taking approximately 30 minutes at download speeds of at least 10 MB/s, and about 5 GB of storage.

On some macOS systems you need to authorise Bell Jar to run, because the app is not code signed. See Apple's guide on running unsigned code, https://support.apple.com/en-us/HT202491.

## Building from source

A complete install from source needs an internet connection and takes about 20 GB on disk.

1. Clone the main branch of the repository: `git clone https://github.com/asoronow/belljar.git`
2. If you do not have yarn, install Node.js and npm (https://nodejs.org/en/download) and run `npm install -g yarn`.
3. In the cloned directory, run `yarn install` to install all dependencies.
4. Run `yarn start` to start Bell Jar.

## Naming and ordering your images

Several steps rely on the order and the names of the images.

- Prepare the images of a brain in anterior to posterior order along the coronal sections, with ascending section indicators in their names, for example `Animal42_s001`, `Animal42_s002`. The ordering and the naming make sure that every step works through the sections in the same order.
- The background-stain image of a section (DAPI or Nissl) and the image of the same section with the cells to count must carry the same name, for example `Animal42_section1` for both.
