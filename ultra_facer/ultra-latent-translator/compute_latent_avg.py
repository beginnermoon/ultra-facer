import torch
from models.stylegan2.model import Generator  # Import your StyleGAN2 generator
from tqdm import tqdm
import argparse

def compute_latent_avg(generator, n_samples=10000, device='cuda'):
    """
    Compute the average latent vector in W-space
    Args:
        generator: StyleGAN2 generator model
        n_samples: Number of samples to average over
        device: Device to perform computation on
    Returns:
        latent_avg: (1, 512) average latent vector
    """
    generator.eval()
    latent_dim = 512
    latent_sum = torch.zeros(1, latent_dim, device=device)
    
    with torch.no_grad():
        for _ in tqdm(range(n_samples), desc="Computing latent average"):
            # Sample random latent in Z-space
            z = torch.randn(1, latent_dim, device=device)
            
            # Map to W-space
            w = generator.style(z)
            
            # Accumulate
            latent_sum += w
            
    latent_avg = latent_sum / n_samples
    return latent_avg

def main():
    parser = argparse.ArgumentParser(description='Compute and save average latent code')
    parser.add_argument('--ckpt', type=str, required=True, 
                       help='Path to StyleGAN2 checkpoint')
    parser.add_argument('--size', type=int, default=256,
                       help='Generator output size')
    parser.add_argument('--n_samples', type=int, default=10000,
                       help='Number of samples for averaging')
    parser.add_argument('--output', type=str, required=True,
                       help='Output path for checkpoint with latent_avg')
    args = parser.parse_args()

    # Setup device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load original generator
    print("Loading generator...")
    generator = Generator(args.size, 512, 8).to(device)
    checkpoint = torch.load(args.ckpt, weights_only=False)
    generator.load_state_dict(checkpoint['g_ema'], strict=False)
    
    # Compute average latent
    print("Computing average latent...")
    latent_avg = compute_latent_avg(generator, args.n_samples, device)
    
    # Create new checkpoint with latent_avg
    print("Saving checkpoint with latent_avg...")
    new_checkpoint = {
        'g_ema': checkpoint['g_ema'],
        'latent_avg': latent_avg.cpu()  # Save to CPU for portability
    }
    
    # Copy any other keys from original checkpoint
    for k, v in checkpoint.items():
        if k not in new_checkpoint:
            new_checkpoint[k] = v
    
    torch.save(new_checkpoint, args.output)
    print(f"Saved checkpoint with latent_avg to {args.output}")

if __name__ == '__main__':
    main()