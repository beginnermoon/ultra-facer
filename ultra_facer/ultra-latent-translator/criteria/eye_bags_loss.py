import torch
import torch.nn as nn
import facer
import torchvision.transforms as transforms
import torch.nn.functional as F

class EyeBagsLoss(nn.Module):
    def __init__(self, opts):
        super(EyeBagsLoss, self).__init__()
        self.opts = opts
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize FACER classifier
        self.face_detector = facer.face_detector("retinaface/mobilenet", device=self.device)
        self.face_attr = facer.face_attr("farl/celeba/224", device=self.device)
        self.face_detector.eval()
        self.face_attr.eval()
        self.labels = self.face_attr.labels
        self.bags_idx = self.labels.index('Chubby')
        
    def __get_predicted_score(self, images):
        #print(f"Batch size: {images.shape[0]}")  # Should be 2 for your case
        """Extract eye bags scores from images using FACER"""
        # Normalize images to [0, 255] range
        images = (images + 1) * 0.5 * 255.0
        images = torch.clamp(images, 0, 255)
        
        if images.shape[1] == 4:
            images = images[:, :3]
        
        scores_list = []
        for img in images:
            img = img.unsqueeze(0)
            # --- ✅ Ensure correct format for facer ---
            if img.shape[2] < 64 or img.shape[3] < 64:
                img = F.interpolate(img, size=(224, 224), mode='bilinear', align_corners=False)
            try:
                faces = self.face_detector(img)
                if faces is not None and len(faces) > 0:
                    face_attrs = self.face_attr(img, faces)
                    if face_attrs is not None and "attrs" in face_attrs and len(face_attrs["attrs"]) > 0:
                        score = face_attrs["attrs"][0][self.bags_idx]
                        # Convert to tensor if it's not already one
                        if not isinstance(score, torch.Tensor):
                            score = torch.tensor(score, device=self.device)
                        scores_list.append(score)
                    else:
                        scores_list.append(torch.tensor(0.5, device=self.device))
                else:
                    scores_list.append(torch.tensor(0.5, device=self.device))
            except Exception as e:
                # Added try & except logic as facer was failing at times due to non conversion to uint8 (if we do this function becomes non differentiable, no gradient flow)
                print(f"FACER failed on one image: {e}")
                scores_list.append(torch.tensor(0.5, device=self.device))

        
        # Stack scores and ensure they require gradients
        scores = torch.stack(scores_list)
        # Make sure scores requires gradients and is connected to the computation graph
        if not scores.requires_grad and self.training:
            scores = scores.clone().detach().requires_grad_(True)
            
        return scores
            
        return scores

    def extract_scores(self, x):
        """Public method to extract scores"""
        return self.__get_predicted_score(x)

    def forward(self, y_hat, y, target_scores, id_logs, label=None):
        n_samples = y.shape[0]
        
        if id_logs is None:
            id_logs = []
        
        # Extract scores
        input_scores = self.__get_predicted_score(y)
        output_scores = self.__get_predicted_score(y_hat)
        
        # Debug prints for gradient flow
        # if self.training:
        #     print(f"\nInput scores requires_grad: {input_scores.requires_grad}")
        #     print(f"Output scores requires_grad: {output_scores.requires_grad}")
        #     print(f"Target scores requires_grad: {target_scores.requires_grad}")
        
        # Calculate loss with scaled terms
        l1_loss = F.l1_loss(output_scores, target_scores)
        #mse_loss = F.l1_loss(output_scores, target_scores)
        #total_loss = mse_loss
        # In the EyeBagsLoss forward method, add:
        #print(f"Total Loss: {l1_loss.item():.4f}")
        # Update logs
        for i in range(n_samples):
            log_dict = {
                f'input_eyebags_{label}': float(input_scores[i].detach()),
                f'output_eyebags_{label}': float(output_scores[i].detach()),
                f'target_eyebags_{label}': float(target_scores[i]),
                f'eyebags_improvement_{label}': float((input_scores[i] - output_scores[i]).detach())
            }
            # print(f"Sample {i} scores - Input: {log_dict[f'input_eyebags_{label}']:.2f}, "
            #     f"Output: {log_dict[f'output_eyebags_{label}']:.2f}, "
            #     f"Target: {log_dict[f'target_eyebags_{label}']:.2f}")
            
            if i < len(id_logs):
                id_logs[i].update(log_dict)
            else:
                id_logs.append(log_dict)
        
        return l1_loss, id_logs