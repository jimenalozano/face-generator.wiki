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

# Hardware availability
Because this is a university project, ITBA provided us an NVIDIA Titan Xp GPU to set up the Face Generator. This seems the best choice, being Docker the second choice considered, as maintainability of the project is one of the top attributes we look at. We expect to have an easy and straight forward access to the generator in order to correct errors, and improve functionalities, while maintaining the functionalities and the precision of the results of the generator to the best possible quality. 
One of the first things we tried to do when we had access to the server, was running the test_nvcc.cu with NVCC:
`nvcc test_nvcc.cu -o test_nvcc -run`



To avoid possible compatibility errors with previously installed drivers and libraries while installing the requirements of stylegan2, ITBA gave us a new image 