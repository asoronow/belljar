# Setup

Bell Jar needs model weights and atlas files that are not part of the app. It downloads them, checks each file against a recorded hash, and keeps them in its home directory, which is `.belljar` in your home folder unless the configuration sets another.

## Model weights

The registration runs on two pretrained models.

| Model | Used for | Size |
| --- | --- | --- |
| Segment Anything ViT-B | Finding the mask of a section | 375.0 MB |
| DINOv2 ViT-S/14 | Describing a section and an atlas slice patch by patch, so that the two can be compared | 88.2 MB |

The weights are kept in the `models` folder of the home directory.

## Atlas files

The default atlas is the adult mouse brain at 10 micrometres: the 2022 release of the Allen CCFv3 annotation, with a Nissl reference image on the same grid.

| File | What it holds | Size |
| --- | --- | --- |
| Allen CCFv3 annotation, 2022 release | The structure id of every voxel | 69.5 MB |
| Blue Brain averaged Nissl reference | The reference image a section is compared with | 479.0 MB |

A third file, a Nissl reference imaged from one brain (390.2 MB), is fetched only when the configuration asks for it.

The atlas files are kept in the `nrrd` folder of the home directory. Each volume is decoded once into the `atlas_cache` folder, and read from there afterwards. The cache of the default atlas takes 6.0 GB of disk; the single-brain Nissl adds another 1.2 GB if it is used. The cache folder can be deleted at any time: the volumes are decoded again the next time they are used.

## The state of a file

A file is reported as one of:

| State | Meaning |
| --- | --- |
| verified | The file is there and a check of it as it is now has been recorded. |
| unverified | The file is there with the registered size and has not been hashed yet. |
| wrong size | The file is there and its size is not the registered one. |
| missing | The file is not there. |

A file whose size or hash is not the registered one is not used and is not deleted. To resolve it, move the file away or delete it and fetch the files again.

## Without the weights

The align step asks for both weight files before its first section, and downloads a file that is missing. When a file is missing and cannot be fetched, the step does not stop: it registers every section with the classical registration, which needs no weights, and reports the reason among its warnings.

## Placing the files by hand

On a machine without network access the files can be copied into place: download them on another machine, check each against its SHA-256, and copy them into the `models` and `nrrd` folders under the names Bell Jar stores them by. The source addresses, hashes and stored names are listed in `python/MODELS.md` and `python/ATLASES.md` of the repository.

## Command line

The same operations are available from a terminal.

- `belljar models status` and `belljar atlas status` list the files with their sizes and states, and change nothing.
- `belljar models fetch` and `belljar atlas fetch` download the files that are missing and check the ones that are there. The atlas command also decodes the volumes into the cache.
