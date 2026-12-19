| Model | Test accuracy | Test macro-F1 | CPU latency | Size | Parameters | Val F1 baseline → tuned |
|---|---|---|---|---|---|---|
| Custom CNN | 0.351 ± 0.000 | 0.376 ± 0.000 | 61.3 ms | 4.7 MB | 1.17 M | n/a → not tuned |
| MobileNetV3-small | 0.595 ± 0.000 | 0.557 ± 0.000 | 12.0 ms | 6.2 MB | 1.52 M | n/a → not tuned |
| ResNet18 | 0.946 ± 0.000 | 0.925 ± 0.000 | 50.5 ms | 44.8 MB | 11.18 M | n/a → not tuned |

Test set: 37 images, never used for training or tuning. Mean ± std over seeds [42].
