# Neuroscience and Fake Memories

< falta ! >

# ITBA's "Dream & Memories" Laboratory and the Innocence Project
The Innocence Project highlights the discretion of the police for the illegitimate use of lethal force, the setting of cases and the judicial consent to incorporate such evidence as valid, resulting in unjust convictions of innocent people in a deficient judicial structure.

One of the experiments that the ITBA Dream Laboratory is carrying out is to help the Innocence Project in correcting wrongful convictions. The Dream Laboratory experiments with faces to investigate how the memory of a crime victim is corrupted and manipulated when the police lineup is carried out and a person is incorrectly identified as the one who committed the crime. Currently, the lab uses a very rustic algorithm to generate similar faces and experiment with them and false memories. However, this algorithm only generates a few faces, limiting the amount of faces to experiment with, and does not allow control over the features of a face and level of similarity between faces generated. This control would be ideal to understand how certain features and similarities affect the creation of false memories, and eventually understand how to prevent them in police lineups. 

Nowadays, neuroscientists at the laboratory know for certain that false memories are very likely to take place when two faces have a very similar contour (face and hair shape), and it is the main goal on their experimentations to test this theory. Having an algorithm that allows them to generate very realistic facial images with a high resolution that have a level of similarity between them and also allows them to control facial features such as maintaining the contour of the facial images, would be a very powerful tool.

This meant 3 main objectives:

1. Generating artificial, realistic and high-quality facial images.
2. Obtaining similar but not equal facial images.
3. Manipulating facial features of a generated image.

< falta más info >

# Artificial Intelligence

_“The true challenge to artiﬁcial intelligence proved to be solving the tasks that are easy for people to perform but hard for people to describe formally—problems that we solve intuitively, that feel automatic, like recognizing spoken words or faces in images” - Ian Goodfellow_

Artificial intelligence is a field that continues to grow, and very fast, with many practical applications and research. Why? Because we are looking for "smart" software to automate routine work, such as understanding speech or images, making medical diagnoses, etc. 

In the early days of artificial intelligence, the field quickly tackled and solved problems that are intellectually difficult for humans but relatively straightforward for computers, problems that can be described by a list of mathematical rules. The real challenge for artificial intelligence turned out to be solving tasks that are easy for people to do but difficult to describe in mathematical rules, problems that we solve intuitively, that feel automatic, like recognizing spoken words or faces in pictures.

The daily life of a person requires an immense amount of knowledge about the world. Much of this knowledge is subjective and intuitive and therefore difficult to articulate in a formal way. Computers need to capture this same knowledge in order to behave intelligently. One of the key challenges in artificial intelligence is how to bring this "informal" knowledge to a computer.

This project is not only about a particular solution, it is also about a solution to these more intuitive problems. This solution is to allow computers to learn from experience and understand the world in terms of a hierarchy of concepts, with each concept defined through its relationship to simpler concepts. By gathering knowledge from experience, this approach avoids the need for humans to formally specify all the knowledge the computer needs. The concept hierarchy allows the computer to learn complicated concepts by building on simpler ones. If we draw a graph showing how these concepts are built on top of each other, the graph is deep, with many layers. For this reason, we call this approach to artificial intelligence deep learning.

# Machine learning and Autoencoders

Artificial intelligence systems need the ability to acquire their own knowledge, they do this by extracting data patterns. This ability is known as machine learning. The performance of these machine learning algorithms depends to a great extent on the representation of the data that is provided to them. Many AI programs can be solved by designing the correct set of features to extract for that program, then providing these characteristics to a machine learning algorithm.

For many tasks, however, it is difficult to know which features to extract. For example, it is very hard to describe exactly what a face looks like in terms of pixel values. One solution to this problem is to use machine learning to discover not only the mapping from representation to output, but also the representation itself. This approach is known as representational learning. A representation learning algorithm can discover a good set of characteristics for a simple task in minutes or for a complex task in hours. A very popular example of a representation learning algorithm is the autoencoder. 

An autoencoder is the combination of an encoder, which converts the input data into a different representation, and a decoder, which converts the new representation back to the original format. Autoencoders are trained to preserve as much information as possible when an input is executed through the encoder and then the decoder, but they are also trained to make the new representation have various properties that make it easier for us to experiment with this new data representation.

When designing functions or algorithms for learning functions, our goal is usually to separate the variation factors that explain the observed data. These factors are often not directly observed. Instead, they can exist as unobserved objects or unobserved forces in the physical world that affect observable quantities. They can also exist as buildings in the human mind that provide useful simplifying explanations or inferred causes from observed data. They can be thought of as concepts or abstractions that help us make sense of the rich variability of the data. For example, with faces, the face frame is a variation factor that greatly influences us when it comes to recognizing a face in an image.

The data is compressed in machine learning to obtain important information about the characteristics of the data. As the model "learns," it simply learns features on each layer (edges, angles, etc.) and associates a combination of features to a specific output. But every time the model learns through a data point, the dimensionality of the image decreases first before finally increasing. Whenever we graph points or think of points in latent space, we can imagine them as coordinates in space where points that are "similar" are closer together on the graph. But what makes two faces "more similar"? A face has distinguishable characteristics (ie, skin color, eye shape, space between eyebrows). All of these can be learned by our models learning patterns in edges, angles, etc. Thus, as dimensionality is reduced, "foreign" information that is distinct from each image (i.e. image background) is "removed" from our representation of latent space, since only the most important characteristics of each image are stored in latent space representations.

# GANs
Generative Adversarial Networks (GAN) are a relatively new concept in Machine Learning, introduced for the first time in 2014 by Ian Goodfellow and his colleagues. Their goal is to synthesize artificial samples, such as images, that are indistinguishable from authentic images. GANs are very effective at the generation of large resolution and high quality images, which is our goal for this project, using face images as the input dataset. 

![image](https://user-images.githubusercontent.com/33078918/129224486-4aff23b2-7061-41b2-973d-0c61241cbbc0.png)

A GAN network consists of the interaction between two networks. A Generator network and a Discriminator network.

As its name implies, the Generator network is in charge of taking noise as input, for example a vector of a simple distribution (such as Gaussian or uniform) and transforming that noise into a sample of the distribution that we are looking for. For facial images, the noise would be transformed into an image of a face because we are looking for the "true" distribution of faces.

The Generator network would be the transformation from one distribution to another, where the other distribution is very complex. But how does the Generator network learn? The other network helps us with that.

The second network, the Discriminator, will receive inputs that are images and its main task will be to discriminate what is real and what is false. The discriminator will start out being quite bad at its job but once trained it will understand what is real and what is false (or try to understand it, because the generator will try hard to confuse it). The output of the Discriminator network of classifying the output generated by the Generative network will function as feedback to learn how to improve its generations. The output of the discriminator represents the probability that the input is true, so it will be a number between 0 and 1. 0 would indicate that it is false, 1 real and 0.5 would imply that the discriminator does not know how to distinguish, which is the same probability as throwing a coin.

The generating network will want to generate faces as realistic as possible in such a way that the discriminator's confidence about what is real and what is not decreases. Ideally, the discriminator should return "I don't know" both when a user asks for real data or when he asks for generated data.

## ProGANs

Although GANs seem to be a very fine design, the first implementations had the same problem: it took too long to train both networks in order to obtain realistic results. One of the first and many implementations of GANs, ProGANs, introduced a key innovation to make this easier: progressive training - training the generator with a very low-resolution image (4×4) and adding a higher resolution layer every time (being 1024x1024 the last layer). Initially learning a simple problem before progressing to learning more complex problems. This meant lower training time for lower resolutions, and using the lower-resolutions training in higher-resolutions training too. Overall, training time decreased significantly, and high resolutions results were achieved.

Although progressive training meant deconstructing the GAN architecture and train multiple times by layers, this architecture was only used to speed up training. Authors of StyleGAN (Style-Based Generator Architecture for Generative Adversarial Networks) saw this innovation and further used it to explore the latent space en each layer. As said by StyleGAN authors:

"Yet the generators continue to operate as black boxes, and despite recent efforts, the understanding of various aspects of the image synthesis process, e.g., the origin of stochastic features, is still lacking. The properties of the latent space are also poorly understood, and the commonly demonstrated latent space interpolations provide no quantitative way to compare different generators against each other."


# A Style-Based Generator Architecture for Generative Adversarial Networks

Today, GANs come in a variety of forms: ProGAN, DCGAN, CycleGAN, SAGAN… Out of so many GANs to choose from, StyleGAN proposes great changes to the original architecture, it generates high resolution images and allows the experimentation of coarse features (pose, face shape) to fine details (hair color) to generate artificial faces. This is done using a mapping network: mapping points in the latent space to an intermediate latent space, where the generator can control the style at each point, and noise can be introduced as a source of variation to be displayed in the output images.

StyleGAN exploits the potential features of the ProGAN Generator multilayer network architecture to allow control of visual features. The higher the layer (and the higher the resolution), the greater the detail of the features it affects. At lower resolutions, greater will be the change in features, and coarser it looks in the image. Authors categorize the effects on features according to resolutions:
1. Coarse resolutions (4x4 – 8x8): high-level aspects such as pose, general hair style, face shape, and eyeglasses.
2. Middle resolutions (16x16 – 32x32): smaller scale facial features such as hair style, eyes open/closed.
3. Fine resolutions (64x64 – 1024x1024): color scheme and microstructures.

The innovations introduced by StyleGAN have a lot to do with the generator network, and the picture below illustrates how it changed from a traditional GAN generator network. The major changes made in the architecture will be described with more detail in the following sections.

![image](https://user-images.githubusercontent.com/33078918/129618044-70102097-035c-441c-9d10-421a98364c50.png)

## Mapping network

The ability to control visual features is very difficult in any GAN architecture because it greatly depends on the training dataset. The traditional GAN doesn’t allow for control over finer styling of the image because it follows its own distribution. For example, if the dataset has a major number of facial images with red hair, then there is a great probability that input values will be mapped to that feature. The only control a user has over the visual features it is changing the input value (latent vector z, as seen in the image above) and obtaining a different generated image. Therefore, if the dataset contains a majority of males with short hair and females with long hair, changing the input to obtain females with short hair would result in a change in gender, because a male with short hair is most likely to be generated. In order to obtain more control over features and styles, StyleGAN introduces another network that allows them to be independent to the training dataset's probability distribution and generate an input vector whose elements are not correlated to the dataset's features. 

![image](https://user-images.githubusercontent.com/33078918/129505229-6a96b8cf-ebbb-4fc6-8b2f-bb05f0b7db7e.png)

This is the key variation in the GAN architecture introduced by StyleGAN. The mapping network maps points in the latent space (input) to another latent space (output), which have the same size, the generator uses to control style at each resolution layer. It encodes the input vector into an intermediate vector whose different elements control different visual features. While a traditional generator feeds the latent code though the input layer only, StyleGAN first maps the input to an intermediate latent space W, which then controls the generator through adaptive instance normalization (AdaIN) at each convolution layer of the synthesis network.

## Synthesis network

![image](https://user-images.githubusercontent.com/33078918/129593569-2ac03aac-29af-4b43-b0e4-5d7355a27542.png)

The synthesis network works like a decoder: it converts the information obtained from the mapping network to the generated image, this being the actual output of the Generator network. However, let us take a look at how these trasnformation takes place. At the above image the letter A can be seen as a layer from the mapping network to the synthesis network. This refers to the learned affine transform: it transforms the intermediate vector W into a scale and bias for each channel of the convolutional layer. It specializes the latent code W to a style Y = (Y_s, Y_b) that control the adaptive instance normalization (AdaIN). The AdaIN module then receives a content input (b in the picture below) and a style input Y (a in the picture below) and aligns the channel-wise mean and variance of (b) to match those of (a) using the scale (Y_s) and bias (Y_b), shifting each channel of the convolutional output. As a result a visual representation of the information (Y or style) from vector W can be obtained. Before the transformation takes place, each feature map x_i or channel is normalized separately and AdaIN adaptively computes the affine parameters from the style input using the formula shown in the above image.

![image](https://user-images.githubusercontent.com/33078918/129616508-654fc831-5b7c-46e6-8674-f3894c138508.png)

## Noise

At each resolution level of the synthesis network another variation takes place in the architecture:

![image](https://user-images.githubusercontent.com/33078918/129626425-4c6964ef-8315-4a50-bce7-1e7010f86eb3.png)

Noise is added in a similar way to the AdaIN process: each channel is added noise before the AdaIN transformation takes place. This is meant to change in a small scale (and at the resolution level it takes place) the visual representation obtained from the synthesis network. This noise inputs are stochastic latent variables that are visual details (and stochastic variations) on a facial image such as freckles, wrinkles, specific hair direction, which at a great resolution can be identified and helps to generate a more realistic output. These are single-channel images consisting of uncorrelated Gaussian noise, and the network feeds a dedicated noise image to each layer of the synthesis network. The noise image is broadcasted to all feature maps using learned per-feature scaling factors and then added to the output of the corresponding convolution. 

An example of a stochastic variable like hair placement can be seen below:

![image](https://user-images.githubusercontent.com/33078918/129628897-b91aa8b4-d8c4-4577-9802-5baeb47109e3.png)

## Style mixing

StyleGAN employs mixing regularization to decorrelate neighboring styles and enables more finegrained control over the generated imagery. During training, a number of images are trained using two latent codes instead of one. When training such images, and at a randomly selected point in the synthesis network, the generator will start using one latent code and then switches to the other one. This operation is know as style mixing. This regularization technique prevents the network from assuming that adjacent styles are correlated.

As a result, multiple images can be combined in a coherent way. Combining two images i1 and i2, the result takes some features from i1 and the rest of the features from i2. For example, the figure below presents examples of images synthesized by mixing two latent codes at various scales. It can be seen that each subset of styles controls meaningful high-level attributes of the image.

![image](https://user-images.githubusercontent.com/33078918/129631447-b17994d6-b68b-4998-90f7-7d02192c285d.png)

# Analyzing and Improving the Image Quality of StyleGAN

A second version of StyleGAN includes changes to the architecture. 

## 