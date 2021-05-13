# Encoder

## How to Use Interpolation and Vector Arithmetic to Explore the GAN Latent Space.

![GANs](https://user-images.githubusercontent.com/33078918/118072678-b479d080-b380-11eb-8e68-16c2aa9409d4.png)

The generative model in the GAN architecture learns to map points in the latent space to generated images. The latent space has no meaning other than the meaning applied to it via the generative model. Yet, the latent space has structure that can be explored, such as by interpolating between points and performing vector arithmetic between points in latent space which have meaningful and targeted effects on the generated images.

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

## How to make changes to the latent vector in order to obtain small perceptual changes in the generated image

