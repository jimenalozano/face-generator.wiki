# Overview of the requirements of stylegan2
* Linux is recommended for performance and compatibility reasons.
* 64-bit Python 3.6 installation
* Numpy 1.14.3 or newer.
* We recommend TensorFlow 1.14, which we used for all experiments in the paper, but TensorFlow 1.15 is also supported on Linux. TensorFlow 2.x is not supported.
* One or more high-end NVIDIA GPUs
* NVIDIA drivers
* CUDA 10.0 toolkit
* cuDNN 7.5
* StyleGAN2 relies on custom TensorFlow ops that are compiled on the fly using NVCC. 