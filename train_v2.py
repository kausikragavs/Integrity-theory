import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image

#custom integrityResNet
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x) 
        return F.relu(out)

class IntegrityResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        self.stage1 = self._make_layer(32, 32, num_blocks=2, stride=1)
        self.stage2 = self._make_layer(32, 64, num_blocks=2, stride=2)
        self.stage3 = self._make_layer(64, 128, num_blocks=2, stride=2)
        
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(ResidualBlock(in_channels, out_channels, s))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.init_conv(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.global_avg_pool(x)
        return torch.flatten(x, 1) #outputs a 128 dimensional vector

#freq branch
class FrequencyNetwork(nn.Module):
    def __init__(self, input_size=256): 
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64) #outputs a 64 dimensional vector
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return F.relu(self.fc2(x))

#fusion layer
class IntegrityFusionModelV2(nn.Module):
    def __init__(self, num_classes=2): 
        super().__init__()
        self.spatial_branch = IntegrityResNet()
        self.freq_branch = FrequencyNetwork(input_size=256) 
        
        #128(custom ResNet) + 64(freq) + 2(metadata)=194
        fused_dim = 128 + 64 + 2 
        
        self.fusion_fc1 = nn.Linear(fused_dim, 128)
        self.dropout = nn.Dropout(0.4) 
        self.fusion_fc2 = nn.Linear(128, num_classes)

    def forward(self, images, freq_tensors, metadata_flags):
        spatial_features = self.spatial_branch(images)
        freq_features = self.freq_branch(freq_tensors)
        fused_vector = torch.cat((spatial_features, freq_features, metadata_flags), dim=1)
        x = F.relu(self.fusion_fc1(fused_vector))
        x = self.dropout(x)
        return self.fusion_fc2(x)

#dataset loading
class IntegrityDatasetV2(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            #normalization to make custom ResNet converge faster
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
        ])
        
        self.filepaths = []
        self.labels = []
        
        print("Scanning dataset directory structure recursively.")
        for root, dirs, files in os.walk(root_dir):
            folder_name = os.path.basename(root).lower()
            if 'real' in folder_name:
                label = 0
            elif 'fake' in folder_name or 'ai' in folder_name:
                label = 1
            else:
                continue 
                
            for img_name in files:
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.filepaths.append(os.path.join(root, img_name))
                    self.labels.append(label)
                        
        print(f"Successfully loaded {len(self.filepaths)} images from the dataset.")

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        img_path = self.filepaths[idx]
        label = self.labels[idx]
        
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception:
            img = Image.new('RGB', (224, 224))
            
        image_tensor = self.transform(img)
        
        #making c2pa = 1 manually so that model learns by experiencing data with c2pa=1 rather than plain data
        has_exif = 1.0 if img.getexif() else 0.0
        has_c2pa = 0.0
        
        #force the model to learn C2PA flags by injecting them into half of the fake images
        if label == 1 and random.random() < 0.5:
            has_c2pa = 1.0
            
        metadata_flags = torch.tensor([has_exif, has_c2pa], dtype=torch.float32)
        
        #freq processing
        raw_tensor = transforms.ToTensor()(img)
        gray_tensor = transforms.Grayscale()(raw_tensor).squeeze(0) 
        
        fft_result = torch.fft.fft2(gray_tensor)
        fft_shifted = torch.fft.fftshift(fft_result)
        magnitude_spectrum = torch.abs(fft_shifted)
        
        center_y, center_x = gray_tensor.shape[0] // 2, gray_tensor.shape[1] // 2 
        cropped_fft = magnitude_spectrum[center_y-8:center_y+8, center_x-8:center_x+8]
        freq_tensor = cropped_fft.flatten() 
        
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return image_tensor, freq_tensor, metadata_flags, label_tensor

#training
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device:{device}")

    train_dir = './dataset'
    
    if not os.path.exists(train_dir):
        print(f"Error: Dataset directory '{train_dir}' not found.Run the extraction script?")
        exit()

    dataset = IntegrityDatasetV2(root_dir=train_dir) 
    if len(dataset) == 0:
        print("Error: no images found.")
        exit()
        
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)

    print("Initializing fusion model.")
    model = IntegrityFusionModelV2(num_classes=2).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    #drops the learning rate by 10x halfway through to help it settle on the finer details
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    #15 epochs gives the model enough time to learn the visual vocabulary
    epochs = 15
    print("Starting training.")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (images, freq_tensors, meta_flags, labels) in enumerate(train_loader):
            images, freq_tensors = images.to(device), freq_tensors.to(device)
            meta_flags, labels = meta_flags.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images, freq_tensors, meta_flags)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            if (batch_idx + 1) % 100 == 0:
                print(f"Batch {batch_idx + 1}/{len(train_loader)}  Loss: {loss.item():.4f}")
            
        scheduler.step() # Update learning rate
        avg_loss = running_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{epoch+1}/{epochs}] completed  avg loss: {avg_loss:.4f}  LR: {current_lr}")
        
    save_path = 'integrity_model_v2.pth'
    torch.save(model.state_dict(), save_path)
    print(f"\nV2 Model successfully saved to {save_path}!")
