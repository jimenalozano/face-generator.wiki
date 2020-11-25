# Abstract
While GAN images became more realistic over time, one of their main challenges is controlling their output, i.e. changing specific features such pose, face shape and hair style in an image of a face. Style-Based Generator Architecture for GANs (StyleGAN), presents a novel model which addresses this challenge. StyleGAN yields state-of-the-art results in the generation of images.

In this work we experiment and exploit these features, within the latent space that StyleGANs provides us, to generate faces with specific characteristics, and ultimately create a tool that allows the customization of these functionalities for experimentation purposes in the ITBA Dream Laboratory. Thus, the laboratory will be able to conduct experiments using a tool that allows them to customize artificial faces, training the network with their own image dataset.

# Introduction

## GAN
Generative Adversarial Networks (GAN) are a relatively new concept in Machine Learning, introduced for the first time in 2014 by Ian Goodfellow and his colleagues. Their goal is to synthesize artificial samples, such as images, that are indistinguishable from authentic images. A common example of a GAN application is to generate artificial face images by learning from a dataset of faces. 
Today, GANs come in a variety of forms: DCGAN, CycleGAN, SAGAN… Out of so many GANs to choose from, StyleGAN generates high resolution images, that allows the experimentation of coarse features (pose, face shape) to fine details (hair color) to generate artificial faces. 

## ITBA Dream Laboratory and the Innocence Project
The Innocence Project highlights the discretion of the police for the illegitimate use of lethal force, the setting of cases and the judicial consent to incorporate such evidence as valid, resulting in unjust convictions of innocent people in a deficient judicial structure.

One of the experiments that the ITBA Dream Laboratory is carrying out is to help the Innocence Project in correcting unjust convictions. The Dream Laboratory experiments with faces to investigate how the memory of a crime victim is corrupted and manipulated when the recognition wheel is carried out and a person is incorrectly identified as the one who committed the crime.  This is why it would be helpful for the laboratory to have an interface where similar faces can be generated from an image bank, modifying some features.