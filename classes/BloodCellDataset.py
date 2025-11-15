from torch.utils.data import Dataset
from torchvision import datasets
import os

class BloodCellDataset(Dataset):
    """Custom dataset for blood cell images."""
    
    def __init__(self, root_dir, preprocessor, split='train'):
        """
        Args:
            root_dir: Dataset root directory
            preprocessor: ImagePreprocessor instance
            split: 'train', 'val' or 'test'
        """
        self.root_dir = os.path.join(root_dir, split)
        self.preprocessor = preprocessor
        self.split = split
        
        # Use torchvision ImageFolder to load data
        self.dataset = datasets.ImageFolder(self.root_dir)
        
        print(f"Dataset {split}: {len(self.dataset)} images")
        print(f"Classes ({len(self.dataset.classes)} types): {self.dataset.classes}")
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        
        # Preprocess image
        use_augmentation = (self.split == 'train')
        image = self.preprocessor.preprocess(image, use_augmentation=use_augmentation)
        
        return image, label
