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