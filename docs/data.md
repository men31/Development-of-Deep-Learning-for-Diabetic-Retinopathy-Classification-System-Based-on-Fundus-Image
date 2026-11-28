# Dataset layout

Acquire the dataset separately under its applicable terms. The original experiments
used APTOS-style fundus images. No images or split manifests are redistributed here.

```text
data/aptos/
  train/
    0/ ... 4/             Images grouped by integer grade
  val/
    0/ ... 4/
  test/
    0/ ... 4/
```

Each split must contain the same class folders, with at least one image in each.
Labels follow alphabetical directory order; numeric names `0` through `4` preserve
grade order for quadratic weighted kappa. Training saves `class_to_idx.json`.

Create splits before augmentation or oversampling. Keep images from the same
patient or acquisition group together when identifiers are available. Check for
duplicates across splits. The package uses your existing split directories and
does not infer patient identity or automatically audit duplicate images.

Balanced sampling affects only the training loader. Validation and test images
are read sequentially without random augmentation. Avoid training batch sizes that
leave a final batch of one image because the classifier uses BatchNorm.

## Feature files

Extraction writes `train.h5`, `val.h5`, and `test.h5`. Each contains:

| Field | Contents |
| --- | --- |
| `features` | Float matrix, one row per image |
| `labels` | Integer grades |
| `paths` | Paths relative to the image dataset root |
| Attributes | Class mapping, configuration, source checkpoint path |

Use original, non-oversampled feature files for `train-ml`. SMOTE is fitted inside
each training fold. Feature exports can contain sensitive source identifiers and
are excluded from Git by default.
