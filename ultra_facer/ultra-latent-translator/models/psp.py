"""
This file defines the core research contribution
"""
import copy
from argparse import Namespace

import torch
from torch import nn
import math
import random
from configs.paths_config import model_paths
from models.encoders import psp_encoders
from models.stylegan2.model import Generator
from models.translator import LatentTranslator


seed_list = [6]

def init_weights(m):
	if isinstance(m, nn.Linear):
		torch.nn.init.xavier_uniform(m.weight)
		m.bias.data.fill_(0.01)

class pSp(nn.Module):

	def __init__(self, opts):
		super(pSp, self).__init__()
		self.set_opts(opts)
		self.n_styles = int(math.log(self.opts.output_size, 2)) * 2 - 2
		# Define architecture
		self.translator = LatentTranslator((18,512), (18,512))
		# self.translator.init_weights()
		self.translator.apply(init_weights)
		self.decoder = Generator(self.opts.output_size, 512, 8)
		self.face_pool = torch.nn.AdaptiveAvgPool2d((256, 256))
		# Load weights if needed
		self.load_weights()

	def load_weights(self):
		if self.opts.checkpoint_path is not None:
			print(f'Loading SAM from checkpoint: {self.opts.checkpoint_path}')
			ckpt = torch.load(self.opts.checkpoint_path, map_location='cpu')
			self.translator.load_state_dict(self.__get_keys(ckpt, 'translator'), strict=False)
		print(f'Loading decoder weights from pretrained path: {self.opts.stylegan_weights}')
		ckpt = torch.load(self.opts.stylegan_weights, weights_only=False)
		self.decoder.load_state_dict(ckpt['g_ema'], strict=True)
		self.__load_latent_avg(ckpt, repeat=self.n_styles)

		# self.pretrained_encoder = self.__load_pretrained_psp_encoder()
		# self.pretrained_encoder.eval()

	def generate(self, num_samples=1, truncation=1, truncation_latent=None):
		device = 'cuda'
		# with torch.no_grad():
        #     seed = random.choice(seed_list) # cycle through seed list
        #     #set_seed(seed)
        #     torch.manual_seed(seed)
        #     sample_z = torch.randn(num_samples, self.latent_size, device=device)  # Latent on GPU
        #     sample, latents = self.decoder(
        #         [sample_z],
        #         truncation=truncation,
        #         truncation_latent=truncation_latent,
        #         return_latents=True
        #     )
		with torch.no_grad():
			#seed = 42
			#seed = random.choice(seed_list) # cycle through seed list
			# set_seed(seed)
			#torch.manual_seed(seed)
			self.latent_size = getattr(self.opts, 'latent_size', 512)
			sample_z = torch.randn(num_samples, self.latent_size, device=device)  # Latent on GPU
			sample, latents = self.decoder(
				[sample_z],
				truncation=truncation,
				truncation_latent=truncation_latent,
				return_latents=True
			)
			
		return sample, latents

	def encode(self, images):
		images = self.face_pool(images)
		latents = self.pretrained_encoder(images) + self.latent_avg
		return latents

	def decode(self, latents):
		return self.decoder([latents], input_is_latent=True, return_latents=False, randomize_noise=False)


	def forward(self, x, latents, target_age, resize=False, latent_mask=None, input_code=False, randomize_noise=True,
				inject_latent=None, return_latents=False, alpha=None, input_is_full=False):
		if input_code:
			codes = x
		else:
			codes = self.translator(latents, target_age) + latents


		if latent_mask is not None:
			for i in latent_mask:
				if inject_latent is not None:
					if alpha is not None:
						codes[:, i] = alpha * inject_latent[:, i] + (1 - alpha) * codes[:, i]
					else:
						codes[:, i] = inject_latent[:, i]
				else:
					codes[:, i] = 0

		input_is_latent = (not input_code) or (input_is_full)
		images, result_latent = self.decoder([codes],
											 input_is_latent=input_is_latent,
											 randomize_noise=randomize_noise,
											 return_latents=return_latents)

		if resize:
			images = self.face_pool(images)

		if return_latents:
			return images, result_latent
		else:
			return images

	def set_opts(self, opts):
		self.opts = opts

	def __load_latent_avg(self, ckpt, repeat=None):
		if 'latent_avg' in ckpt:
			self.latent_avg = ckpt['latent_avg'].to(self.opts.device)
			if repeat is not None:
				self.latent_avg = self.latent_avg.repeat(repeat, 1)
			print(f">>>>>>>>>>>> Loaded average latent of shape {self.latent_avg.shape}")
		else:
			self.latent_avg = None

	def __get_pretrained_psp_encoder(self):
		opts_encoder = vars(copy.deepcopy(self.opts))
		opts_encoder['input_nc'] = 3
		opts_encoder = Namespace(**opts_encoder)
		encoder = psp_encoders.GradualStyleEncoder(50, 'ir_se', self.n_styles, opts_encoder)
		return encoder

	def __load_pretrained_psp_encoder(self):
		print(f'Loading pSp encoder from checkpoint: {self.opts.pretrained_psp_path}')
		ckpt = torch.load(self.opts.pretrained_psp_path, map_location='cpu')
		encoder_ckpt = self.__get_keys(ckpt, name='encoder')
		encoder = self.__get_pretrained_psp_encoder()
		encoder.load_state_dict(encoder_ckpt, strict=False)
		return encoder

	@staticmethod
	def __get_keys(d, name):
		if 'state_dict' in d:
			d = d['state_dict']
		d_filt = {k[len(name) + 1:]: v for k, v in d.items() if k[:len(name)] == name}
		return d_filt
