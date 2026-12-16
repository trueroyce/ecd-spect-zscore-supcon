# Third-party notices

The zero-fill elastic augmentation classes in `scripts/pretrain_supcon.py` adapt
the [TorchIO v0.20.23 elastic deformation implementation](https://github.com/TorchIO-project/torchio/blob/v0.20.23/src/torchio/transforms/augmentation/spatial/random_elastic_deformation.py).
Copyright 2020 Fernando Pérez-García. These portions retain the
[Apache License 2.0](LICENSES/TorchIO-Apache-2.0.txt).
The modification changes the floating-point resampling fill from the channel minimum to zero;
the random control-point sampling and interpolation are preserved.
This notice does not assign a license to the rest of the repository.
