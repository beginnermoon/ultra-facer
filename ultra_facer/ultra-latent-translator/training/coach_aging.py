import os
import random
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')

from PIL import Image

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F

from utils import common, train_utils
from utils.latent_criteria import quality_criteria
from criteria import id_loss, w_norm
from configs import data_configs
from configs.transforms_config import AgingTransforms
# from datasets.images_dataset import ImagesDataset
from augmentations import AgeTransformer
from criteria.lpips.lpips import LPIPS
from criteria.aging_loss import AgingLoss
from models.psp import pSp
from training.ranger import Ranger
from criteria.eye_loss import EyeLoss
from criteria.mouth_loss import MouthLoss
from criteria.eye_bags_loss import EyeBagsLoss
class Coach:
    def __init__(self, opts):
      self.opts = opts

      self.global_step = opts.start_step

      self.device = 'cuda'
      self.opts.device = self.device

      # Initialize network
      self.net = pSp(self.opts).to(self.device)

      # Initialize loss
      self.mse_loss = nn.MSELoss().to(self.device).eval()
      self.l1_loss = nn.L1Loss().to(self.device).eval()
      if self.opts.lpips_lambda > 0:
        self.lpips_loss = LPIPS(net_type='alex').to(self.device).eval()
      if self.opts.id_lambda > 0:
        self.id_loss = id_loss.IDLoss().to(self.device).eval()
      if self.opts.w_norm_lambda > 0:
        self.w_norm_loss = w_norm.WNormLoss(opts=self.opts)
      if self.opts.eye_bags_lambda > 0:  # Update config to include this parameter
          self.eye_bags_loss = EyeBagsLoss(self.opts)
      if self.opts.eye_loss_lambda > 0:
        self.eye_loss = EyeLoss(self.opts).to(self.device).eval()
      if self.opts.mouth_loss_lambda > 0:
        self.mouth_loss = MouthLoss(self.opts).to(self.device).eval()
      # Initialize optimizer
      self.optimizer = self.configure_optimizers()

      # Initialize dataset
      # self.train_dataset, self.test_dataset = self.configure_datasets()
      # self.train_dataloader = DataLoader(self.train_dataset,
      # 								   batch_size=self.opts.batch_size,
      # 								   shuffle=True,
      # 								   num_workers=int(self.opts.workers),
      # 								   drop_last=True)
      # self.test_dataloader = DataLoader(self.test_dataset,
      # 								  batch_size=self.opts.test_batch_size,
      # 								  shuffle=False,
      # 								  num_workers=int(self.opts.test_workers),
      # 								  drop_last=True)

      self.age_transformer = AgeTransformer(target_age=self.opts.target_age)

      # Initialize logger
      log_dir = os.path.join(opts.exp_dir, 'logs')
      os.makedirs(log_dir, exist_ok=True)
      self.logger = SummaryWriter(log_dir=log_dir)

      # Initialize checkpoint dir
      self.checkpoint_dir = os.path.join(opts.exp_dir, 'checkpoints')
      os.makedirs(self.checkpoint_dir, exist_ok=True)
      self.best_val_loss = None
      if self.opts.save_interval is None:
        self.opts.save_interval = self.opts.max_steps

      # Initialize state to get next data
      self.generate_data = True
      # self.train_iterator = iter(self.train_dataloader) 

    def perform_forward_pass(self, x, latents, target_age):
      y_hat, latent = self.net.forward(x, latents, target_age, return_latents=True)
      return y_hat, latent

    def __set_target_to_source(self, x, input_ages):
      return [torch.cat((img, age * torch.ones((1, img.shape[1], img.shape[2])).to(self.device)))
          for img, age in zip(x, input_ages)]

    def get_next_batch(self):
      try:
        # Get the next batch
        x, latents  = next(self.train_iterator)
      except StopIteration:
        # If StopIteration is raised, reinitialize the iterator for the next epoch
        self.train_iterator = iter(self.train_dataloader)
        x, latents = next(self.train_iterator).cuda()
        print("Starting next epoch")
    
      # Target y is the same as x since its an unpaired dataset, so we discard it
      return x.cuda(), latents.cuda()

    def generate_data_batch(self):
      with torch.no_grad():
        images, latents = self.net.generate(num_samples=self.opts.batch_size)
      return images, latents
    

    def get_next_data(self, data_loader, depth=0):
      self.generate_data = True
      if self.generate_data:
        images, latents = self.net.generate(num_samples=self.opts.batch_size)
      else: 
        images, latents =  self.get_next_batch(data_loader), None
        images = images.to(self.device)
        with torch.no_grad():
          latents = self.net.encode(images)
          images, _ = self.net.decode(latents) # Use the inversion as the input image 

      if not quality_criteria(images) and depth < 6:		
        return self.get_next_data(None, depth=depth+1)
      # self.generate_data = not self.generate_data
      else:
        return images, latents

    def get_latent(self):
      # latent = torch.load("latents/55_60.pt", weights_only=True)
      # latent = torch.load("output/new_decoder_young_ages/latents/14_23.pt", weights_only=True)
      latent = torch.load("/home/pragtato/ultra/generated/latents/20.pt", weights_only=True)
      with torch.no_grad():
        image, _ = self.net.decode(latent)
      return image, latent

    def train(self):
      print("Batch size is ", self.opts.batch_size)
      while self.global_step < self.opts.max_steps:
        self.net.train()
        self.optimizer.zero_grad()

        # x, xlatents = self.get_next_batch()
        x, xlatents = self.generate_data_batch()
        # x, xlatents = self.get_latent()
        y = x.clone()
        x, y = x.to(self.device).float(), y.to(self.device).float()
        input_eye_bags = self.eye_bags_loss.extract_scores(x)

                # Determine if we should keep original eye bags level (similar to no aging concept)
        #no_change = random.random() <= (1. / 3)
        no_change = False

        if no_change:
                    target_scores = input_eye_bags
        else:
                    if self.opts.target_eye_bags == "remove":
                        target_scores = torch.zeros_like(input_eye_bags)
                    elif self.opts.target_eye_bags == "add":
                        target_scores = torch.ones_like(input_eye_bags)
                    elif self.opts.target_eye_bags == "uniform_random":
                        target_scores = torch.rand_like(input_eye_bags)
                    else:
                        target_scores = torch.zeros_like(input_eye_bags)  # Default to removing

        # Set the target in the input tensor's last channel
        x_input = [torch.cat((img, score * torch.ones((1, img.shape[1], img.shape[2])).to(self.device)))
                  for img, score in zip(x, target_scores)]
        x_input = torch.stack(x_input)
                #target_scores = x_input[:, -1, 0, 0] #Doubtful remove
                # Perform forward pass on real images
        y_hat, yhat_latent = self.perform_forward_pass(x_input, xlatents, target_scores)
        loss, loss_dict, id_logs = self.calc_loss(x, y, y_hat, yhat_latent, xlatents,
                                                target_scores=target_scores,
                                                input_scores=input_eye_bags,
                                                no_change=no_change,
                                                data_type="real")
                # # In your coach's training loop, print the target and output scores
                # print(f"Target scores range: {target_scores.min():.3f} to {target_scores.max():.3f}")
                # print(f"Output scores range: {output_scores.min():.3f} to {output_scores.max():.3f}")
        loss.backward()
                # In your training loop, after loss.backward()
                # def check_gradients():
                #     has_grad = False
                #     for name, param in self.net.named_parameters():
                #         if param.grad is not None:
                #             grad_norm = param.grad.norm()
                #             if grad_norm > 0:
                #                 has_grad = True
                #                 print(f"Parameter {name} has gradient norm: {grad_norm}")
                #     return has_grad

                # Add after loss.backward()
                # if self.global_step % 100 == 0:  # Print every 100 steps
                #     print("\nChecking gradients after eye bags loss...")
                #     has_grad = check_gradients()
                #     print(f"Network has gradients: {has_grad}")
                # Perform cycle on generated images by setting the target scores to the original input scores
        y_hat_clone = y_hat.clone().detach().requires_grad_(True)
        y_hat_latents_clone = yhat_latent.clone().detach().requires_grad_(True)

        input_scores_clone = input_eye_bags.clone().detach().requires_grad_(True)
        y_hat_inverse = [torch.cat((img, score * torch.ones((1, img.shape[1], img.shape[2])).to(self.device)))
                      for img, score in zip(y_hat_clone, input_scores_clone)]
        y_hat_inverse = torch.stack(y_hat_inverse)
        reverse_target_scores = input_scores_clone
        y_recovered, latent_cycle = self.perform_forward_pass(y_hat_inverse, y_hat_latents_clone, input_scores_clone)
        loss, cycle_loss_dict, cycle_id_logs = self.calc_loss(x, y, y_recovered, latent_cycle,xlatents,
                                                            target_scores=reverse_target_scores,
                                                            input_scores=input_eye_bags,
                                                            no_change=no_change,
                                                            data_type="cycle")
        loss.backward()


        # In your coach.py, after loss.backward()
        # if self.global_step % 100 == 0:  # Print every 100 steps
        #     print(f"\nOutput scores grad: {y_hat.grad is not None}")
        #     print(f"Eye bags loss: {loss_dict['loss_eye_bags_real']}")
        self.optimizer.step()

        # Combine the logs of both forwards
        for idx, cycle_log in enumerate(cycle_id_logs):
            id_logs[idx].update(cycle_log)
        loss_dict.update(cycle_loss_dict)
        loss_dict["loss"] = loss_dict["loss_real"] + loss_dict["loss_cycle"]

        # Logging related
        if self.global_step % self.opts.image_interval == 0 or \
                (self.global_step < 1000 and self.global_step % 25 == 0):
            self.parse_and_log_images(id_logs=id_logs, x=x, y=y, y_hat=y_hat, y_recovered=y_recovered, title='images/train/faces')

        if self.global_step % self.opts.board_interval == 0:
            self.print_metrics(loss_dict, prefix='train')
            self.log_metrics(loss_dict, prefix='train')

        # Validation related
        val_loss_dict = None
        if self.global_step % self.opts.val_interval == 0 or self.global_step == self.opts.max_steps:
            val_loss_dict = self.validate()
            if val_loss_dict and (self.best_val_loss is None or val_loss_dict['loss'] < self.best_val_loss):
                self.best_val_loss = val_loss_dict['loss']
                self.checkpoint_me(val_loss_dict, is_best=True)

        if self.global_step % self.opts.save_interval == 0 or self.global_step == self.opts.max_steps:
            if val_loss_dict is not None:
                self.checkpoint_me(val_loss_dict, is_best=False)
            else:
                self.checkpoint_me(loss_dict, is_best=False)

        if self.global_step == self.opts.max_steps:
            print('OMG, finished training!')
            break

        self.global_step += 1
    def validate(self):
        return None
        self.net.eval()
        agg_loss_dict = []
        for batch_idx, batch in enumerate(self.test_dataloader):
            x, y = batch
            with torch.no_grad():
                x, y = x.to(self.device).float(), y.to(self.device).float()

                # Get current eye bags scores
                input_eye_bags = self.eye_bags_loss.extract_scores(x)

                # Determine if we should keep original eye bags level
                no_change = False
                
                if no_change:
                    target_scores = input_eye_bags
                else:
                    if self.opts.target_eye_bags == "remove":
                        target_scores = torch.zeros_like(input_eye_bags)
                    elif self.opts.target_eye_bags == "add":
                        target_scores = torch.ones_like(input_eye_bags)
                    elif self.opts.target_eye_bags == "uniform_random":
                        target_scores = torch.rand_like(input_eye_bags)
                    else:
                        target_scores = torch.zeros_like(input_eye_bags)  # Default to removing

                # Set the target in the input tensor's last channel
                x_input = [torch.cat((img, score * torch.ones((1, img.shape[1], img.shape[2])).to(self.device)))
                          for img, score in zip(x, target_scores)]
                x_input = torch.stack(x_input)

                # Perform forward pass on real images
                y_hat, latent = self.perform_forward_pass(x_input)
                _, cur_loss_dict, id_logs = self.calc_loss(x, y, y_hat, latent,
                                                          target_scores=target_scores,
                                                          input_scores=input_eye_bags,
                                                          no_change=no_change,
                                                          data_type="real")

                # Perform cycle on generated images by setting the target scores to the original input scores
                y_hat_inverse = [torch.cat((img, score * torch.ones((1, img.shape[1], img.shape[2])).to(self.device)))
                              for img, score in zip(y_hat, input_eye_bags)]
                y_hat_inverse = torch.stack(y_hat_inverse)
                reverse_target_scores = input_eye_bags
                y_recovered, latent_cycle = self.perform_forward_pass(y_hat_inverse)
                loss, cycle_loss_dict, cycle_id_logs = self.calc_loss(x, y, y_recovered, latent_cycle,
                                                                    target_scores=reverse_target_scores,
                                                                    input_scores=input_eye_bags,
                                                                    no_change=no_change,
                                                                    data_type="cycle")

                # Combine the logs of both forwards
                for idx, cycle_log in enumerate(cycle_id_logs):
                    id_logs[idx].update(cycle_log)
                cur_loss_dict.update(cycle_loss_dict)
                cur_loss_dict["loss"] = cur_loss_dict["loss_real"] + cur_loss_dict["loss_cycle"]

                agg_loss_dict.append(cur_loss_dict)

                # Logging related
                self.parse_and_log_images(id_logs=id_logs, x=x, y=y, y_hat=y_hat, y_recovered=y_recovered, title='images/test/faces')

                # For first step just do sanity test on small amount of data
                # if self.global_step == 0 and batch_idx >= 4:
                #     self.net.train()
                #     return None  # Do not log, inaccurate in first batch

        loss_dict = train_utils.aggregate_loss_dict(agg_loss_dict)
        self.log_metrics(loss_dict, prefix='test')
        self.print_metrics(loss_dict, prefix='test')

        self.net.train()
        return loss_dict
    def checkpoint_me(self, loss_dict, is_best):
      save_name = 'best_model.pt' if is_best else f'iteration_{self.global_step}.pt'
      save_dict = self.__get_save_dict()
      checkpoint_path = os.path.join(self.checkpoint_dir, save_name)
      torch.save(save_dict, checkpoint_path)
      with open(os.path.join(self.checkpoint_dir, 'timestamp.txt'), 'a') as f:
        if is_best:
          f.write('**Best**: Step - {}, '
              'Loss - {:.3f} \n{}\n'.format(self.global_step, self.best_val_loss, loss_dict))
        else:
          f.write(f'Step - {self.global_step}, \n{loss_dict}\n')

    def configure_optimizers(self):
      params = list(self.net.translator.parameters())
      if self.opts.train_decoder:
        params += list(self.net.decoder.parameters())
      if self.opts.optim_name == 'adam':
        optimizer = torch.optim.Adam(params, lr=self.opts.learning_rate)
      else:
        optimizer = Ranger(params, lr=self.opts.learning_rate)
      return optimizer

    def configure_datasets(self):
      from datasets.latent_dataset import LatentDataset
      transforms = AgingTransforms(None).get_transforms()["transform_test"]
      train_dataset = LatentDataset("generated", transform=transforms)
      return train_dataset, None

    def calc_loss(self, x, y, y_hat, latent, target_latent, target_scores, input_scores, no_change, data_type="real"):
      loss_dict = {}
      id_logs = []
      loss = 0.0
      if self.opts.id_lambda > 0:
        weights = None
        if self.opts.use_weighted_id_loss:  # Apply weighted ID loss
            severity_diffs = torch.abs(target_scores - input_scores)
            weights = train_utils.compute_cosine_weights(x=severity_diffs)
        loss_id, sim_improvement, id_logs = self.id_loss(y_hat, y, x, label=data_type, weights=weights)
        loss_dict[f'loss_id_{data_type}'] = float(loss_id)
        loss_dict[f'id_improve_{data_type}'] = float(sim_improvement)
      loss = loss_id * self.opts.id_lambda
      if self.opts.eye_loss_lambda > 0:
        loss_eye = self.eye_loss(y_hat, y)
        loss_dict[f'loss_eye_{data_type}'] = float(loss_eye)
        loss += loss_eye * self.opts.eye_loss_lambda
      if self.opts.mouth_loss_lambda > 0:
        loss_mouth = self.mouth_loss(y_hat, y)
        loss_dict[f'loss_mouth_{data_type}'] = float(loss_mouth)
        loss += loss_mouth * self.opts.mouth_loss_lambda
      if False: # self.opts.l2_lambda > 0:   # Compare output and original latent
        loss_latent= F.mse_loss(latent, target_latent, reduction='mean') 
        loss_dict[f'loss_l_latent{data_type}'] = float(loss_latent)
        if data_type == "real" and not no_change:
          latent_lambda = 3
        else:
          latent_lambda = 10
        loss += loss_latent * latent_lambda
      
      if self.opts.l2_lambda > 0:
        loss_l2 = F.l1_loss(y_hat, y, reduction='mean')
        loss_dict[f'loss_l2_{data_type}'] = float(loss_l2)
        if data_type == "real" and not no_change:
          l2_lambda = self.opts.l2_lambda_aging
        else:
          l2_lambda = self.opts.l2_lambda
        loss += loss_l2 * l2_lambda
      if self.opts.eye_bags_lambda > 0:
          eye_bags_loss, current_id_logs = self.eye_bags_loss(y_hat, y, target_scores=target_scores, id_logs = id_logs, label=data_type)
          loss_dict[f'loss_eye_bags_{data_type}'] = float(eye_bags_loss)
          loss += eye_bags_loss * self.opts.eye_bags_lambda
      if self.opts.lpips_lambda > 0:
        loss_lpips = self.lpips_loss(y_hat, y)
        loss_dict[f'loss_lpips_{data_type}'] = float(loss_lpips)
        if data_type == "real" and not no_change:
          lpips_lambda = self.opts.lpips_lambda_aging
        else:
          lpips_lambda = self.opts.lpips_lambda
        loss += loss_lpips * lpips_lambda
      if self.opts.lpips_lambda_crop > 0:
        loss_lpips_crop = self.lpips_loss(y_hat[:, :, 35:223, 32:220], y[:, :, 35:223, 32:220])
        loss_dict['loss_lpips_crop'] = float(loss_lpips_crop)
        loss += loss_lpips_crop * self.opts.lpips_lambda_crop
      if self.opts.l2_lambda_crop > 0:
        loss_l2_crop = F.l1_loss(y_hat[:, :, 35:223, 32:220], y[:, :, 35:223, 32:220], reduction='mean')
        loss_dict['loss_l2_crop'] = float(loss_l2_crop)
        loss += loss_l2_crop * self.opts.l2_lambda_crop
      if self.opts.w_norm_lambda > 0:
        loss_w_norm = self.w_norm_loss(latent, latent_avg=self.net.latent_avg)
        loss_dict[f'loss_w_norm_{data_type}'] = float(loss_w_norm)
        loss += loss_w_norm * self.opts.w_norm_lambda
      if self.opts.aging_lambda > 0:
        aging_loss, id_logs = self.aging_loss(y_hat, y, target_ages, id_logs, label=data_type)
        loss_dict[f'loss_aging_{data_type}'] = float(aging_loss)
        loss += aging_loss * self.opts.aging_lambda
      loss_dict[f'loss_{data_type}'] = float(loss)
      if data_type == "cycle":
        loss = loss * self.opts.cycle_lambda
      return loss, loss_dict, id_logs

    def log_metrics(self, metrics_dict, prefix):
      for key, value in metrics_dict.items():
        self.logger.add_scalar(f'{prefix}/{key}', value, self.global_step)

    def print_metrics(self, metrics_dict, prefix):
      print(f'Metrics for {prefix}, step {self.global_step}')
      for key, value in metrics_dict.items():
        print(f'\t{key} = ', value)

    def parse_and_log_images(self, id_logs, x, y, y_hat, y_recovered, title, subscript=None, display_count=2):
      im_data = []
      for i in range(1):
        cur_im_data = {
          'input_face': common.tensor2im(x[i]),
          'target_face': common.tensor2im(y[i]),
          'output_face': common.tensor2im(y_hat[i]),
          'recovered_face': common.tensor2im(y_recovered[i])
        }
        if id_logs is not None:
          for key in id_logs[i]:
            cur_im_data[key] = id_logs[i][key]
        im_data.append(cur_im_data)
      self.log_images(title, im_data=im_data, subscript=subscript)

    def parse_single_image(self, t, age):
      img = common.tensor2im(t[0])
      img_dir = os.path.join(self.logger.log_dir, "single_image")
      os.makedirs(img_dir, exist_ok=True)
      path = os.path.join(img_dir, f"{self.global_step}_{int(age.item() * 100)}.jpg")
      img.save(path)

    def log_images(self, name, im_data, subscript=None, log_latest=False):
      fig = common.vis_faces(im_data)
      step = self.global_step
      if log_latest:
        step = 0
      if subscript:
        path = os.path.join(self.logger.log_dir, name, '{}_{:04d}.jpg'.format(subscript, step))
      else:
        path = os.path.join(self.logger.log_dir, name, '{:04d}.jpg'.format(step))
      os.makedirs(os.path.dirname(path), exist_ok=True)
      fig.savefig(path)
      plt.close(fig)

    def __get_save_dict(self):
      save_dict = {
        'state_dict': self.net.state_dict(),
        'opts': vars(self.opts)
      }
      # save the latent avg in state_dict for inference if truncation of w was used during training
      if self.net.latent_avg is not None:
        save_dict['latent_avg'] = self.net.latent_avg
      return save_dict
