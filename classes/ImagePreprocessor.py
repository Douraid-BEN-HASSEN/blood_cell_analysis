"""
Image Preprocessor for Blood Cell Classification.
Handles preprocessing, normalization, and augmentation.
"""

import torch
from torchvision import transforms
from PIL import Image
import numpy as np


class ImagePreprocessor:
    """
    Preprocessor for blood cell images.
    Handles normalization, resizing, and augmentation.
    """
    
    def __init__(
        self,
        image_size: int = 128,
        normalize: bool = True,
        augment: bool = False
    ):
        """
        Args:
            image_size: Target image size (default: 128 for blood cells)
            normalize: Apply ImageNet normalization
            augment: Apply data augmentation
        """
        self.image_size = image_size
        self.normalize = normalize
        self.augment = augment
        
        # Base transforms
        base_transforms = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ]
        
        # Normalization (ImageNet stats)
        if normalize:
            base_transforms.append(
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            )
        
        self.base_transform = transforms.Compose(base_transforms)
        
        # Augmentation transforms
        if augment:
            augment_transforms = [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=180),  # Cells can be in any orientation
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.1,
                    hue=0.05
                ),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.1, 0.1),
                    scale=(0.9, 1.1)
                ),
                transforms.ToTensor()
            ]
            
            if normalize:
                augment_transforms.append(
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    )
                )
            
            self.augment_transform = transforms.Compose(augment_transforms)
        else:
            self.augment_transform = self.base_transform
    
    def preprocess(self, image, use_augmentation: bool = False):
        """
        Preprocess a single image.
        
        Args:
            image: PIL Image or numpy array
            use_augmentation: Whether to apply augmentation
            
        Returns:
            torch.Tensor: Preprocessed image
        """
        # Convert to PIL if numpy array
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Apply transforms
        if use_augmentation and self.augment:
            return self.augment_transform(image)
        else:
            return self.base_transform(image)
    
    def preprocess_batch(self, images, use_augmentation: bool = False):
        """
        Preprocess a batch of images.
        
        Args:
            images: List of PIL Images or numpy arrays
            use_augmentation: Whether to apply augmentation
            
        Returns:
            torch.Tensor: Batch of preprocessed images
        """
        processed = [self.preprocess(img, use_augmentation) for img in images]
        return torch.stack(processed)
    
    def denormalize(self, tensor):
        """
        Denormalize a tensor for visualization.
        
        Args:
            tensor: Normalized tensor
            
        Returns:
            torch.Tensor: Denormalized tensor
        """
        if not self.normalize:
            return tensor
        
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        
        return tensor * std + mean
    
    def to_pil(self, tensor):
        """
        Convert a tensor to PIL Image.
        
        Args:
            tensor: Image tensor
            
        Returns:
            PIL.Image: PIL Image
        """
        if self.normalize:
            tensor = self.denormalize(tensor)
        
        # Clamp to [0, 1]
        tensor = torch.clamp(tensor, 0, 1)
        
        # Convert to numpy and transpose
        img_np = tensor.cpu().numpy().transpose(1, 2, 0)
        img_np = (img_np * 255).astype(np.uint8)
        
        return Image.fromarray(img_np)
