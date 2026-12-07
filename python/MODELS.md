# Model weights

The registration runs on two pretrained models. Their weights are not part of the package. Belljar downloads the two files, checks each against the hash recorded below, and keeps them in the models directory.

## The files

### Segment Anything ViT-B

The checkpoint of the ViT-B variant of Segment Anything, published by Meta AI. The registration uses it to find the mask of a section. It is loaded by `belljar.registration.sam.load_sam_predictor`.

| | |
| --- | --- |
| Stored as | `sam_vit_b.pth` |
| Source | https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth |
| SHA-256 | `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912` |
| Size | 375042383 bytes (375.0 MB) |
| Licence | Apache-2.0, as stated in https://github.com/facebookresearch/segment-anything |

### DINOv2 ViT-S/14

The weights of the DINOv2 ViT-S/14 model trained on the LVD-142M dataset, published by Meta AI, as converted for the `timm` library under the name `vit_small_patch14_dinov2.lvd142m`. The registration uses the model to describe a section and an atlas slice patch by patch, so that the two can be compared. It is loaded by `belljar.registration.features.load_dinov2_extractor`, which reads the file directly and never contacts the Hugging Face hub.

| | |
| --- | --- |
| Stored as | `dinov2_vit_s14.safetensors` |
| Source | https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/4610ca143709d58a633b6397a74412c2c3842454/model.safetensors |
| SHA-256 | `04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081` |
| Size | 88240510 bytes (88.2 MB) |
| Licence | Apache-2.0, as stated in https://github.com/facebookresearch/dinov2 |

The source address names one revision of the repository, so the file behind it does not change. At its source the file is called `model.safetensors`.

The same facts are kept in code, in `belljar.registration.weights`, which is what the application reads.

## Where the files are stored

The models directory is `models` under the Belljar home directory, which is `~/.belljar` unless `home_dir` is set in the configuration. With the default configuration the two files are:

```
~/.belljar/models/sam_vit_b.pth
~/.belljar/models/dinov2_vit_s14.safetensors
```

The same directory holds `manifest.json`. For every weight file that has been checked it records the name, the SHA-256, the size, the source address, when the file was downloaded (`fetched_at`, which is `null` for a file placed by hand), when it was first verified (`verified_at`), and the modification time the file had when it was checked. A file whose size and modification time still match its record is used without being hashed again. The manifest can be deleted at any time. The files are then hashed once more the next time they are used.

The checkpoint of the position estimator, `best_model.pt`, is kept in the same directory. It is found by `belljar.estimation.model_manager.ensure_model`, it has no registered hash, and the commands below do not list it or touch it.

## Commands

`belljar models status` lists the two files with their sizes and how each one stands. It reads the directory and the manifest and changes nothing. A file is reported as one of:

| State | Meaning |
| --- | --- |
| verified | The file is there and the manifest records a check of it as it is now. |
| unverified | The file is there with the registered size and has not been hashed yet. |
| wrong size | The file is there and its size is not the registered one. |
| missing | The file is not there. |

`belljar models fetch` downloads the files that are missing, showing progress on the terminal, and hashes the ones that are there and not yet verified. It exits with status 1 when a file could not be made ready.

The JSON-RPC server offers the same two operations as `models.status` and `models.fetch`. `models.status` is answered at once. `models.fetch` is queued as a job, like a pipeline step, and needs a request id. While a file downloads, the server sends its usual `progress` notifications under that id, with the bytes received as `current` and the size of the file as `total`. A `cancel` of the request stops the download between two chunks, and nothing of the unfinished file is kept. The docstring of `belljar.server` describes the protocol.

Code that needs both files calls `belljar.registration.weights.ensure_registration_weights(config)`, which returns their paths once they are verified. It raises `WeightsUnavailableError` when a file is missing and cannot be downloaded, and `WeightsMismatchError` when a file is not the registered one.

## The align step and the weights

The align step asks for both files before its first section. A file that is missing is downloaded then, as `belljar models fetch` does it, with the download shown as the progress of the step. With `fetch_weights` set to `false` under `align` in the configuration, or with `--no-fetch` on `belljar align` and `belljar run`, the step downloads nothing.

When a file is missing and is not fetched, or its download fails, the step does not stop. It registers every section with the classical registration, which needs no weights. It logs a warning, returns the reason among its warnings, and writes it into the report of every section as `fallback_reason` under `method`. With `classical_fallback` set to `false` under `align`, or with `--no-fallback` on `belljar align` and `belljar run`, the step fails with the reason instead.

Three things are not a reason to fall back, and stop the step before its first section with nothing written: a file that is not the registered one, with the message described below; a file that verifies and cannot be loaded as the weights of its model; and a library of a model that is not installed. The error names the file or the library.

## How a file is checked

A download is written beside its final place under a name ending in `.part` and hashed while it arrives. It is moved into place only when its size and its SHA-256 are the registered ones. Otherwise the `.part` file is deleted. A download that brings fewer bytes than registered is reported as unavailable, because trying again may succeed. A download of the registered size with another hash, or of more bytes than registered, is reported as a mismatch, and the error names the file, the expected hash and the hash received.

The request for a download carries the default user agent of Python's `urllib`, which is `Python-urllib/` followed by the version of Python, for example `Python-urllib/3.12`. It carries nothing that identifies the user, the machine or Belljar. Both source addresses are https, and a redirect is followed only to another https address.

A file that is already in the models directory is checked before its first use. A file whose size is not the registered one is refused without being hashed, and the error names the file and both sizes. A file of the registered size is hashed, and if the hash is not the registered one the error names the file and both hashes. In either case Belljar does not use the file and does not delete it. To resolve it, move the file away or delete it and run `belljar models fetch`, or replace it with the file from the source address.

## Placing the files by hand

On a machine without network access the files can be copied into place.

1. On a machine with network access, download both source addresses given above, with a browser or with a command such as `curl -L -o sam_vit_b.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth`.
2. Check each file against its SHA-256 above. Use `shasum -a 256 FILE` on macOS, `sha256sum FILE` on Linux, or `certutil -hashfile FILE SHA256` on Windows.
3. Copy the files to the models directory of the target machine under the names given as "Stored as". The DINOv2 file has to be renamed from `model.safetensors` to `dinov2_vit_s14.safetensors`.
4. On the target machine, run `belljar models status`. Both files should be listed as unverified.
5. Run `belljar models fetch`. With both files in place it downloads nothing: it hashes them, records the check in the manifest, and lists them as verified.

Step 5 is optional. A file that has not been verified is hashed the first time the registration asks for it.

## Atlas files

The files of the default atlas are fetched and checked in the same way, into another directory. They are described in `ATLASES.md`.
