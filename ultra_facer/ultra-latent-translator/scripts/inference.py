# from argparse import Namespace
# import os
# import time
# from tqdm import tqdm
# from PIL import Image
# import numpy as np
# import torch
# from torch.utils.data import DataLoader
# import torch.nn.functional as F
# import sys
# sys.path.append(".")
# sys.path.append("..")
# from configs import data_configs
# from datasets.inference_dataset import InferenceDataset
# from datasets.augmentations import AgeTransformer
# from utils.common import tensor2im, log_image
# from options.test_options import TestOptions
# from models.psp import pSp

# def run():
#     test_opts = TestOptions().parse()
#     out_path_results = os.path.join(test_opts.exp_dir, 'inference_results')
#     out_path_coupled = os.path.join(test_opts.exp_dir, 'inference_coupled')
#     os.makedirs(out_path_results, exist_ok=True)
#     os.makedirs(out_path_coupled, exist_ok=True)

#     # Parse target ages from the argument
#     try:
#         age_groups = [int(age) for age in test_opts.target_age.split(',')]
#     except ValueError:
#         raise ValueError("The --target_age argument must be a comma-separated list of integers (e.g., 20,80,100).")
    
#     # Create directories for each target age group
#     for age in age_groups:
#         os.makedirs(os.path.join(out_path_results, str(age)), exist_ok=True)

#     # update test options with options used during training
#     ckpt = torch.load(test_opts.checkpoint_path, map_location='cpu')
#     opts = ckpt['opts']
#     opts.update(vars(test_opts))
#     opts = Namespace(**opts)

#     net = pSp(opts)
#     net.eval()
#     net.cuda()

#     print(f'Loading dataset for {opts.dataset_type}')
#     dataset_args = data_configs.DATASETS[opts.dataset_type]
#     transforms_dict = dataset_args['transforms'](opts).get_transforms()

#     # Use the InferenceDataset with latent_path provided
#     dataset = InferenceDataset(root=opts.data_path,
#                              transform=transforms_dict['transform_inference'],
#                              opts=opts,
#                              return_path=True,
#                              latent_path=opts.optimized_latent_path)  # Use the latent path from options

#     dataloader = DataLoader(dataset,
#                           batch_size=opts.test_batch_size,
#                           shuffle=False,
#                           num_workers=int(opts.test_workers),
#                           drop_last=False)

#     if opts.n_images is None:
#         opts.n_images = 1

#     global_time = []
#     global_i = 0
    
#     for batch in tqdm(dataloader):
#         if global_i >= opts.n_images:
#             break
            
#         with torch.no_grad():
#             # Handle batch data from InferenceDataset (which now returns image, path, latent)
#             input_batch, paths, latents = batch
            
#             # Process input batch
#             input_batch = input_batch.cuda().float()
#             latents = latents.cuda().float()
            
#             for age_str in age_groups:
#                 age = torch.ones(len(input_batch)).to('cuda') * age_str
#                 age = age / 100.  # Normalize age to 0-1 range
                
#                 print(f"Running on target age: {age_str}")
                
#                 tic = time.time()
#                 # Use the loaded latents instead of generating them
#                 result_batch = net(input_batch, latents, age, randomize_noise=False, resize=opts.resize_outputs)
#                 toc = time.time()
#                 global_time.append(toc - tic)
                
#                 for i in range(len(result_batch)):
#                     result = tensor2im(result_batch[i])
#                     im_path = paths[i]
                    
#                     # Create coupled output if requested
#                     if opts.couple_outputs or global_i % 100 == 0:
#                         input_im = log_image(input_batch[i], opts)
#                         resize_amount = (1024, 1024)
#                         res = np.concatenate([np.array(input_im.resize(resize_amount)),
#                                             np.array(result.resize(resize_amount))], axis=1)
                        
#                         # Save coupled image
#                         image_name = os.path.basename(im_path)
#                         coupled_filename = f"{os.path.splitext(image_name)[0]}_age_{age_str}.jpg"
#                         coupled_save_path = os.path.join(out_path_coupled, coupled_filename)
#                         Image.fromarray(res).save(coupled_save_path)
                    
#                     # Save individual result
#                     age_out_path_results = os.path.join(out_path_results, str(age_str))
#                     image_name = os.path.basename(im_path)
#                     im_save_path = os.path.join(age_out_path_results, os.path.splitext(image_name)[0] + '.jpg')
#                     Image.fromarray(np.array(result)).save(im_save_path, 'JPEG', quality=85)
            
#             global_i += len(input_batch)

#     stats_path = os.path.join(test_opts.exp_dir, 'stats.txt')
#     result_str = 'Runtime {:.4f}+-{:.4f}'.format(np.mean(global_time), np.std(global_time))
#     print(result_str)
#     with open(stats_path, 'w') as f:
#         f.write(result_str)

# if __name__ == '__main__':
#     run()
# from argparse import Namespace
# import os
# import time
# from tqdm import tqdm
# from PIL import Image
# import numpy as np
# import torch
# from torch.utils.data import DataLoader
# import sys
# sys.path.append(".")
# sys.path.append("..")

# from configs import data_configs
# from inference_dataset import InferenceDataset
# from utils.common import tensor2im
# from options.test_options import TestOptions
# from models.psp import pSp

# def run():
#     test_opts = TestOptions().parse()
#     base_out_dir = os.path.join(test_opts.exp_dir, 'generated')
#     base_latent_dir = os.path.join(test_opts.exp_dir, 'generated_latents')
#     os.makedirs(base_out_dir, exist_ok=True)
#     os.makedirs(base_latent_dir, exist_ok=True)

#     # Parse target eye bags values from the argument
#     try:
#         eyebags_values = [float(val) for val in test_opts.target_eye_bags.split(',')]
#         # Validate the values are between 0 and 1
#         if not all(0 <= val <= 1 for val in eyebags_values):
#             raise ValueError("Eye bags values must be between 0 and 1")
#     except ValueError:
#         raise ValueError("The --target_eye_bags argument must be a comma-separated list of float values between 0 and 1 (e.g., 0.0,0.5,1.0)")

#     # Create directories for each target value (both images and latents)
#     for val in eyebags_values:
#         # Format directory name to avoid floating point precision issues
#         dir_name = f"{val:.1f}"
#         os.makedirs(os.path.join(base_out_dir, dir_name), exist_ok=True)
#         os.makedirs(os.path.join(base_latent_dir, dir_name), exist_ok=True)

#     # Update test options with options used during training
#     ckpt = torch.load(test_opts.checkpoint_path, map_location='cpu')
#     opts = ckpt['opts']
#     opts.update(vars(test_opts))
#     opts = Namespace(**opts)

#     net = pSp(opts)
#     net.eval()
#     net.cuda()

#     print(f'Loading dataset for {opts.dataset_type}')
#     dataset_args = data_configs.DATASETS[opts.dataset_type]
#     transforms_dict = dataset_args['transforms'](opts).get_transforms()
#     dataset = InferenceDataset(root=opts.data_path,
#                               transform=transforms_dict['transform_inference'],
#                               opts=opts)
#     dataloader = DataLoader(dataset,
#                            batch_size=opts.test_batch_size,
#                            shuffle=False,
#                            num_workers=int(opts.test_workers),
#                            drop_last=False)

#     if opts.n_images is None:
#         opts.n_images = len(dataset)

#     global_time = []
    
#     for target_value in eyebags_values:
#         print(f"Running on eye bags target value: {target_value:.1f}")
#         global_i = 0
        
#         for input_batch in tqdm(dataloader):
#             if global_i >= opts.n_images:
#                 break
                
#             with torch.no_grad():
#                 input_cuda = input_batch.cuda().float()
#                 batch_size = input_cuda.size(0)
                
#                 # Create target scores as a fixed value for each image in batch
#                 target_scores = torch.full((batch_size,), target_value, device='cuda')
                
#                 # Add target scores as additional channel
#                 target_channel = target_scores.view(-1, 1, 1, 1).expand(-1, 1, input_cuda.size(2), input_cuda.size(3))
#                 input_with_target = torch.cat([input_cuda, target_channel], dim=1)
                
#                 tic = time.time()
#                 result_batch, latent_batch = run_on_batch(input_with_target, net, opts)
#                 toc = time.time()
#                 global_time.append(toc - tic)

#                 for i in range(len(input_batch)):
#                     result = tensor2im(result_batch[i])
#                     im_path = dataset.paths[global_i]
                    
#                     # Save in value-specific directory using formatted string
#                     val_out_dir = os.path.join(base_out_dir, f"{target_value:.1f}")
#                     val_latent_dir = os.path.join(base_latent_dir, f"{target_value:.1f}")
                    
#                     image_name = os.path.basename(im_path)
#                     base_name = os.path.splitext(image_name)[0]
                    
#                     # Save image
#                     im_save_path = os.path.join(val_out_dir, base_name + '.jpg')
#                     Image.fromarray(np.array(result)).save(im_save_path, 'JPEG', quality=85)
                    
#                     # Save latent
#                     latent_save_path = os.path.join(val_latent_dir, base_name + '.pt')
#                     torch.save(latent_batch[i].cpu(), latent_save_path)
                    
#                     global_i += 1

#     stats_path = os.path.join(test_opts.exp_dir, 'stats.txt')
#     result_str = 'Runtime {:.4f}+-{:.4f}'.format(np.mean(global_time), np.std(global_time))
#     print(result_str)
    
#     with open(stats_path, 'w') as f:
#         f.write(result_str)

# def run_on_batch(inputs, net, opts):
#     # Modified to return both generated images and latent codes
#     result_batch, latent_batch = net(inputs, randomize_noise=False, resize=opts.resize_outputs, return_latents=True)
#     return result_batch, latent_batch

# if __name__ == '__main__':
#     run()
# from argparse import Namespace
# import os
# import time
# from tqdm import tqdm
# from PIL import Image
# import numpy as np
# import torch

# import sys
# sys.path.append(".")
# sys.path.append("..")

# from configs import data_configs
# from utils.common import tensor2im
# from options.test_options import TestOptions
# from models.psp import pSp


# def run():
#     test_opts = TestOptions().parse()
    
#     # --- Output Directories ---
#     base_out_dir = os.path.join(test_opts.exp_dir, 'generated')
#     base_latent_dir = os.path.join(test_opts.exp_dir, 'generated_latents')
#     os.makedirs(base_out_dir, exist_ok=True)
#     os.makedirs(base_latent_dir, exist_ok=True)
    
#     # Parse target eye bags values from the argument
#     try:
#         eyebags_values = [float(val) for val in test_opts.target_eye_bags.split(',')]
#         # Validate the values are between 0 and 1
#         if not all(0 <= val <= 1 for val in eyebags_values):
#             raise ValueError("Eye bags values must be between 0 and 1")
#     except ValueError:
#         raise ValueError("The --target_eye_bags argument must be a comma-separated list of float values between 0 and 1 (e.g., 0.0,0.5,1.0)")

#     # Create directories for each target value (both images and latents)
#     for val in eyebags_values:
#         # Format directory name to avoid floating point precision issues
#         dir_name = f"{val:.1f}"
#         os.makedirs(os.path.join(base_out_dir, dir_name), exist_ok=True)
#         os.makedirs(os.path.join(base_latent_dir, dir_name), exist_ok=True)

#     # Update test options with options used during training
#     ckpt = torch.load(test_opts.checkpoint_path, map_location='cpu')
#     opts = ckpt['opts']
#     opts.update(vars(test_opts))
    
#     # Ensure n_images has a proper value
#     if opts.get('n_images') is None:
#         opts['n_images'] = test_opts.n_images or 10
    
#     opts = Namespace(**opts)

#     net = pSp(opts)
#     net.eval()
#     net.cuda()

#     # --- Number of Latents to Generate ---
#     n_latents = test_opts.n_images or 10
#     print(f"Generating and saving {n_latents} latents...")

#     global_time = []

#     # Store generated latents for later processing
#     generated_latents = []
    
#     for i in tqdm(range(n_latents)):
#         with torch.no_grad():
#             # Generate a random latent and corresponding image
#             image, latent = net.generate(num_samples=1)
#             image, latent = image.cuda(), latent.cuda()
#             generated_latents.append((image, latent))

#     # --- Process each target value ---
#     for target_value in eyebags_values:
#         print(f"Running on eye bags target value: {target_value:.1f}")
        
#         for i, (image, latent) in enumerate(generated_latents):
#             with torch.no_grad():
#                 # Create target scores
#                 target_scores = torch.full((1,), target_value, device='cuda')
                
#                 # Add target scores as additional channel to the image
#                 # Assuming image shape is [1, 3, H, W]
#                 target_channel = target_scores.view(-1, 1, 1, 1).expand(-1, 1, image.size(2), image.size(3))
#                 input_with_target = torch.cat([image, target_channel], dim=1)
                
#                 tic = time.time()
#                 # You'll need to define or import the run_on_batch function
#                 result_batch, latent_batch = net(input_with_target, resize=False)  # Adjust based on your model
#                 toc = time.time()
#                 global_time.append(toc - tic)

#                 # Convert and save result
#                 result = tensor2im(result_batch[0])
                
#                 # Save in value-specific directory
#                 val_out_dir = os.path.join(base_out_dir, f"{target_value:.1f}")
#                 val_latent_dir = os.path.join(base_latent_dir, f"{target_value:.1f}")
                
#                 # Save image
#                 image_name = f"generated_{i:07d}.jpg"
#                 im_save_path = os.path.join(val_out_dir, image_name)
#                 Image.fromarray(np.array(result)).save(im_save_path, 'JPEG', quality=85)
                
#                 # Save latent
#                 latent_name = f"generated_{i:07d}.pt"
#                 latent_save_path = os.path.join(val_latent_dir, latent_name)
#                 torch.save(latent_batch[0].cpu(), latent_save_path)

#     # --- Save Runtime Stats ---
#     stats_path = os.path.join(test_opts.exp_dir, 'stats.txt')
#     result_str = f'Runtime {np.mean(global_time):.4f} ± {np.std(global_time):.4f}'
#     print(result_str)
#     with open(stats_path, 'w') as f:
#         f.write(result_str)


# if __name__ == '__main__':
#     run()

from argparse import Namespace
import os
import time
from tqdm import tqdm
from PIL import Image
import numpy as np
import torch

import sys
sys.path.append(".")
sys.path.append("..")

from configs import data_configs
from utils.common import tensor2im
from options.test_options import TestOptions
from models.psp import pSp


def run():
    test_opts = TestOptions().parse()
    
    # --- Output Directories ---
    base_out_dir = os.path.join(test_opts.exp_dir, 'generated')
    base_latent_dir = os.path.join(test_opts.exp_dir, 'generated_latents')
    os.makedirs(base_out_dir, exist_ok=True)
    os.makedirs(base_latent_dir, exist_ok=True)
    
    # Parse target eye bags values from the argument
    try:
        eyebags_values = [float(val) for val in test_opts.target_eye_bags.split(',')]
        # Validate the values are between 0 and 1
        if not all(0 <= val <= 1 for val in eyebags_values):
            raise ValueError("Eye bags values must be between 0 and 1")
    except ValueError:
        raise ValueError("The --target_eye_bags argument must be a comma-separated list of float values between 0 and 1 (e.g., 0.0,0.5,1.0)")

    # Create directories for each target value (both images and latents)
    for val in eyebags_values:
        # Format directory name to avoid floating point precision issues
        dir_name = f"{val:.1f}"
        os.makedirs(os.path.join(base_out_dir, dir_name), exist_ok=True)
        os.makedirs(os.path.join(base_latent_dir, dir_name), exist_ok=True)

    # Update test options with options used during training
    ckpt = torch.load(test_opts.checkpoint_path, map_location='cpu')
    opts = ckpt['opts']
    opts.update(vars(test_opts))
    
    # Ensure n_images has a proper value
    if opts.get('n_images') is None:
        opts['n_images'] = test_opts.n_images or 10
    
    opts = Namespace(**opts)

    net = pSp(opts)
    net.eval()
    net.cuda()

    # --- Number of Latents to Generate ---
    n_latents = test_opts.n_images or 10
    print(f"Generating and saving {n_latents} latents...")

    global_time = []

    # Store generated latents for later processing
    generated_latents = []
    
    for i in tqdm(range(n_latents)):
        with torch.no_grad():
            # Generate a random latent and corresponding image
            image, latent = net.generate(num_samples=1)
            image, latent = image.cuda(), latent.cuda()
            generated_latents.append((image, latent))

    # --- Process each target value ---
    for target_value in eyebags_values:
        print(f"Running on eye bags target value: {target_value:.1f}")
        
        for i, (image, latent) in enumerate(generated_latents):
            with torch.no_grad():
                # Create target scores tensor
                target_scores = torch.full((1,), target_value, device='cuda')
                
                tic = time.time()
                # Call the model with the required arguments
                # Based on the error, the model expects (self, x, latents, target_age)
                result_batch = net(image, latents=latent, target_age=target_scores)
                toc = time.time()
                global_time.append(toc - tic)

                # Convert and save result
                result = tensor2im(result_batch[0])
                
                # Save in value-specific directory
                val_out_dir = os.path.join(base_out_dir, f"{target_value:.1f}")
                val_latent_dir = os.path.join(base_latent_dir, f"{target_value:.1f}")
                
                # Save image
                image_name = f"generated_{i:07d}.jpg"
                im_save_path = os.path.join(val_out_dir, image_name)
                Image.fromarray(np.array(result)).save(im_save_path, 'JPEG', quality=85)
                
                # Save latent (the modified latent after transformation)
                latent_name = f"generated_{i:07d}.pt"
                latent_save_path = os.path.join(val_latent_dir, latent_name)
                
                # Note: You might want to get the modified latent from the model output
                # If the model returns both image and latent, adjust accordingly
                # For now, saving the original latent
                torch.save(latent[0].cpu(), latent_save_path)

    # --- Save Runtime Stats ---
    stats_path = os.path.join(test_opts.exp_dir, 'stats.txt')
    result_str = f'Runtime {np.mean(global_time):.4f} ± {np.std(global_time):.4f}'
    print(result_str)
    with open(stats_path, 'w') as f:
        f.write(result_str)


if __name__ == '__main__':
    run()