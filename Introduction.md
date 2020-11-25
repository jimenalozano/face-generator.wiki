# GAN
Generative Adversarial Networks (GAN) are a relatively new concept in Machine Learning, introduced for the first time in 2014 by Ian Goodfellow and his colleagues. Their goal is to synthesize artificial samples, such as images, that are indistinguishable from authentic images. GANs are very effective at the generation of large resolution and high quality images, which is our goal for this project, using face images as the input dataset. 

However, an extension to the GAN architecture, Style-Based Generator Architecture for Generative Adversarial Networks, or StyleGAN, further worked on functionalities that were missing or needed to be improved in GAN:

\begin{displayquote}
"Yet the generators continue to operate as black boxes, and despite recent efforts, the understanding of various aspects of the image synthesis process, e.g., the origin of stochastic features, is still lacking. The properties of the latent space are also poorly understood, and the commonly demonstrated latent space interpolations provide no quantitative way to compare different generators against each other."
\end{displayquote}

# A Style-Based Generator Architecture for Generative Adversarial Networks
Today, GANs come in a variety of forms: DCGAN, CycleGAN, SAGAN… Out of so many GANs to choose from, StyleGAN proposes great changes to the original architecture, it generates high resolution images and allows the experimentation of coarse features (pose, face shape) to fine details (hair color) to generate artificial faces. This is done using a mapping network: mapping points in the latent space to an intermediate latent space, where the generator can control the style at each point, and noise can be introduced as a source of variation to be displayed in the output images, this being what we will experiment with.

# ITBA Dream Laboratory and the Innocence Project
The Innocence Project highlights the discretion of the police for the illegitimate use of lethal force, the setting of cases and the judicial consent to incorporate such evidence as valid, resulting in unjust convictions of innocent people in a deficient judicial structure.

One of the experiments that the ITBA Dream Laboratory is carrying out is to help the Innocence Project in correcting unjust convictions. The Dream Laboratory experiments with faces to investigate how the memory of a crime victim is corrupted and manipulated when the recognition wheel is carried out and a person is incorrectly identified as the one who committed the crime.  This is why it would be helpful for the laboratory to have an interface where similar faces can be generated from an image bank, modifying some features.