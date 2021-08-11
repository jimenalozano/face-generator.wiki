# Latent Space

## What is Latent Space?

It simply means a representation of compressed data. If you have trained a model to classify digits, then you have also trained the model to learn the ‘structural similarities’ between images. In fact, this is how the model is able to classify digits in the first place- by learning the features of each digit. If it seems that this process is ‘hidden’ from you, it’s because it is. Latent, by definition, means “hidden.”

The concept of “latent space” is important because its utility is at the core of ‘deep learning’ — learning the features of data and simplifying data representations for the purpose of finding patterns

## Explore the GAN Latent Space.

![GANs](https://user-images.githubusercontent.com/33078918/118072678-b479d080-b380-11eb-8e68-16c2aa9409d4.png)

The generative model in the GAN architecture learns to map points in the latent space to generated images. The latent space has no meaning other than the meaning applied to it via the generative model. Yet, the latent space has structure that can be explored, such as by interpolating between points and performing vector arithmetic between points in latent space which have meaningful and targeted effects on the generated images.

Through training, the generator learns to map points into the latent space with specific output images and this mapping will be different each time the model is trained. The latent space has structure when interpreted by the generator model, and this structure can be queried and navigated for a given model. A series of points can be created on a linear path between two points in the latent space, such as two generated images. These points can be used to generate a series of images that show a transition between the two generated images. Finally, the points in the latent space can be kept and used in simple vector arithmetic to create new points in the latent space that, in turn, can be used to generate images. This is an interesting idea, as it allows for the intuitive and targeted generation of images.

In this latent space, faces and face features (e.g., maleness) can be represented as linear combinations of each other, and different concepts (e.g., male, smile) can be manipulated using simple linear operations. 

![FaceLatentSpace](https://user-images.githubusercontent.com/33078918/118076879-674e2c80-b389-11eb-82c3-e53adde013af.png)

## StyleGAN2 Architecture and Latent Space

The distinguishing feature of StyleGAN is its unconventional generator architecture. Instead of feeding the input latent code z ∈ Z only to the beginning of a the network, the mapping network f first transforms it to an intermediate latent code w ∈ W. Affine transforms then produce styles that control the layers of the synthesis network g via adaptive instance normalization (AdaIN). Additionally, stochastic variation is facilitated by providing additional random noise maps to the synthesis network. It has been demonstrated that this design allows the intermediate latent space W to be much less entangled than the input latent space Z. Therefore, W is the relevant latent space from the
synthesis network’s point of view. 

One of the main strengths of StyleGAN is the ability to control the generated images via style mixing, i.e., by feeding a different latent w to different layers at inference time. In practice, style modulation may amplify certain feature maps by an order of magnitude or more.

![StyleGAN2 Architecture](https://user-images.githubusercontent.com/33078918/118078707-20623600-b38d-11eb-99fa-cafbb01bb10b.png)

StyleGAN2 redesigned the architecture of the StyleGAN synthesis network. (a) The original StyleGAN, where `A` denotes a learned affine transform from W that produces a style and `B` is a noise broadcast operation. (b) The same diagram with full detail. Here we have broken the AdaIN to explicit normalization followed by modulation, both operating on the mean and standard deviation per feature map. We have also annotated the learned weights (_w_), biases (_b_), and constant input (_c_), and redrawn the gray boxes so that one style is active per box. (c) We make several changes to the original architecture that are justified in the main text. We remove some redundant operations at the beginning, move the addition of _b_ and `B` to be outside active area of a style, and adjust only the standard deviation per feature map. (d) The revised architecture enables us to replace instance normalization with a “demodulation” operation, which we apply to the weights associated with each convolution layer.

A fixed-size step in _W_ results in a non-zero, fixed-magnitude change in the image. We can measure the deviation from this ideal empirically by stepping into random directions in the image space and observing the corresponding _w_ gradients. These gradients should have close to an equal length regardless of _w_ or the image-space direction, indicating that the mapping from the latent space to image space is well-conditioned. 

### Projection of images to latent space

The generator uses a mapping function _g_(w): W -> Y to map a latent code to an image. w ∈ W, y ∈ Y, y image.

Inverting the synthesis network _g_ is an interesting problem that has many applications. Manipulating a given image in the latent feature space requires finding a matching latent code _w_ for it first. Previous research suggests that instead of finding a common latent code _w_, the results improve if a separate _w_ is chosen for each layer of the generator. The same approach was used in an early encoder implementation. While extending the latent space in this fashion finds a closer match to a given image, it also enables projecting arbitrary images that should have no latent representation. Instead, we concentrate on finding latent codes in the original, unextended latent space, as these correspond to images that the generator could have produced. 

Given a target image x, we seek to find the corresponding w ∈ W and per-layer noise maps denoted n_i ∈ R r_i×r_i where i is the layer index and r_i denotes the resolution of the ith noise map. The baseline StyleGAN generator in 1024×1024 resolution has 18 noise inputs, i.e., two for each resolution from 4×4 to 1024×1024 pixels. Our improved architecture has one fewer noise input because we do not add noise to the learned 4×4 constant. Before optimization, we compute µ_w = E_z f(z) by running g 10 000 random latent codes z through the mapping network f. We also approximate the scale of W by computing σ^2_w = E_z||f(z) - µ_w||, i.e., the average square Euclidean distance to the center. At the beginning of optimization, we initialize w = µ_w and n_i = N(0, 1) for all i.

The trainable parameters are the components of w as well as all components in all noise maps n_i. The optimization is run for 1000 iterations using Adam optimizer with default parameters. Maximum learning rate is λmax = 0.1, and it is ramped up from zero linearly during the first 50 iterations and ramped down to zero using a cosine schedule during the last 250 iterations. In the first three quarters of the optimization we
add Gaussian noise to w when evaluating the loss function. This adds stochasticity to the optimization and stabilizes finding of the global optimum.

# StyleGAN2 Implementation

## Initiate TensorFlow session

In order for pickle.load() to work, you will need to have the dnnlib source directory in your PYTHONPATH and a tf.Session set as default. The session can initialized by calling dnnlib.tflib.init_tf().

```bash
dnnlib.tflib.init_tf()
```

## Loading the network

The pre-trained networks are stored as standard pickle files on Google Drive. To load the StyleGAN2 for FFHQ dataset at 1024×1024 pre-trained network:

```bash
network_pkl = 'gdrive:networks/stylegan2-ffhq-config-f.pkl'
_G, _D, Gs = pretrained_networks.load_networks(network_pkl)
```

_G = Instantaneous snapshot of the generator. Mainly useful for resuming a previous training run.

_D = Instantaneous snapshot of the discriminator. Mainly useful for resuming a previous training run.

Gs = Long-term average of the generator. Yields higher-quality results than the instantaneous snapshot.

The above code downloads the file and unpickles it to yield 3 instances of dnnlib.tflib.Network. To generate images, you will typically want to use Gs – the other two networks are provided for completeness.

## Generate random images

```bash
Gs_kwargs = dnnlib.EasyDict()
Gs_kwargs.output_transform = dict(func=tflib.convert_images_to_uint8, nchw_to_nhwc=True)
Gs_kwargs.randomize_noise = False
Gs_kwargs.truncation_psi = truncation_psi

rnd = np.random.RandomState()
tflib.set_vars({var: rnd.randn(*var.shape.as_list()) for var in noise_vars})

images = Gs.run(seed, None, **Gs_kwargs)
```

## Keyword arguments

* `truncation_psi` and `truncation_cutoff` control the truncation trick that that is performed by default when using `Gs` (ψ=0.7, cutoff=8). It can be disabled by setting `truncation_psi=1` or `is_validation=True`, and the image quality can be further improved at the cost of variation by setting e.g. `truncation_psi=0.5`. Note that truncation is always disabled when using the sub-networks directly. The average w needed to manually perform the truncation trick can be looked up using `Gs.get_var('dlatent_avg')`. 

* `randomize_noise` determines whether to use re-randomize the noise inputs for each generated image (`True`, default) or whether to use specific noise values for the entire minibatch (`False`). The specific values can be accessed via the `tf.Variable` instances that are found using `[var for name, var in Gs.components.synthesis.vars.items() if name.startswith('noise')]`.

* When using the mapping network directly, you can specify `dlatent_broadcast=None` to disable the automatic duplication of `dlatents` over the layers of the synthesis network.

* Runtime performance can be fine-tuned via `structure='fixed'` and `dtype='float16'`. The former disables support for progressive growing, which is not needed for a fully-trained generator, and the latter performs all computation using half-precision floating point arithmetic.

## Accessing sub-networks of the generator

Look up `Gs.components.mapping` and `Gs.components.synthesis` to access individual sub-networks of the generator. Similar to `Gs`, the sub-networks are represented as independent instances of dnnlib.tflib.Network:

```bash
src_latents = np.stack(np.random.RandomState(seed).randn(Gs.input_shape[1]) for seed in src_seeds)
src_dlatents = Gs.components.mapping.run(src_latents, None) # [seed, layer, component]
src_images = Gs.components.synthesis.run(src_dlatents, randomize_noise=False, **synthesis_kwargs)
```

The above code is from generate_figures.py. It first transforms a batch of latent vectors into the intermediate W space using the mapping network and then turns these vectors into a batch of images using the synthesis network. The dlatents array stores a separate copy of the same w vector for each layer of the synthesis network to facilitate style mixing.

The exact details of the generator are defined in training/networks_stylegan.py (see G_style, G_mapping, and G_synthesis).

## Generating a series of images that show a transition between the two generated images

```bash
vector_size = Gs.input_shape[1:][0]
seeds = expand_seed(seed_from, seed_to, vector_size)
diff = seeds[1] - seeds[0]
step = diff / steps
current = seeds[0]
for i in range(steps):
    transition_seeds.append(current)
    current = current + step
for seed in transition_seed:
    Gs.run(seed, None, **Gs_kwargs)
```

The above code shows how a transition between two images `seed_from` and `seed_to` can be achieved. Each seed represents

## How to make changes to the latent vector in order to obtain small perceptual changes in the generated image

Latent vectors (or directions) that represent changes to certain features in facial images were obtained for each of the following attributes:

* Age
* Beauty
* Emotion: angry
* Emotion: disgust
* Emotion: easy
* Emotion: fear
* Emotion: happy
* Emotion: sad
* Emotion: surprise
* Eyes open
* Gender
* Smile

These attributes are represented as numpy files that contain the latent directions the latent vectors representing the facial images will change to when the following arithmetic operations are applied:

1. The latent direction of the attribute is multiplied to a scalar value representing the intensity of the attribute that wants to be seen.
2. The latent direction is added to the latent vector.

```bash
new_latent_vector = latent_vector.copy()
new_latent_vector[0][:8] = (latent_vector[0] + intensity * direction)[:8]
```

The above code shows how the operation is done, with `latent_vector` being the latent vector of the encoded facial image, `direction` the attribute represented with another latent vector and `intensity` the scalar representing the intensity of the directional change.