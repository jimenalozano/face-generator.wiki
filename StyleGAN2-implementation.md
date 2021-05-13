# Encoder

## Initiate TensorFlow session

`dnnlib.tflib.init_tf()`

## Loading the network
The pre-trained networks are stored as standard pickle files on Google Drive. To load the StyleGAN2 for FFHQ dataset at 1024×1024 pre-trained network:

`network_pkl = 'gdrive:networks/stylegan2-ffhq-config-f.pkl'`

`_G, _D, Gs = pretrained_networks.load_networks(network_pkl)`

_G = Instantaneous snapshot of the generator. Mainly useful for resuming a previous training run.
_D = Instantaneous snapshot of the discriminator. Mainly useful for resuming a previous training run.
Gs = Long-term average of the generator. Yields higher-quality results than the instantaneous snapshot.

## How to make changes to the latent vector in order to obtain small perceptual changes in the generated image

