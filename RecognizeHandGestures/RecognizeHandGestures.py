import torch
from PIL import Image
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms

class RecognizeHandGesturesNet(torch.nn.Module):
    def __init__(self):
        super(RecognizeHandGesturesNet, self).__init__()
        # 3*3 CONV  64
        self.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)

        # Batch Normalization
        self.batch_norm = torch.nn.BatchNorm2d(64)

        # 3*3 CONV  64
        self.conv2 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        # Batch Normalization
        self.batch_norm2 = torch.nn.BatchNorm2d(64)

        # POOL
        self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)

        # 3*3 CONV  64
        self.conv3 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        # Batch Normalization
        self.batch_norm3 = torch.nn.BatchNorm2d(64)
        
        # 3*3 CONV  64
        self.conv4 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        # Batch Normalization
        self.batch_norm4 = torch.nn.BatchNorm2d(64)

        # POOL
        self.pool2 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

        # # 3*3 CONV  64
        # self.conv5 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        
        # # 3*3 CONV  64
        # self.conv6 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        # # POOL
        # self.pool3 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

        # # 3*3 CONV  512
        # self.conv7 = torch.nn.Conv2d(64, 512, kernel_size=3, stride=1, padding=1)

        # # 3*3 CONV  512
        # self.conv8 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

        # # 3*3 CONV  512
        # self.conv9 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

        # # POOL
        # self.pool4 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

        # # 3*3 CONV  512
        # self.conv10 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

        # # 3*3 CONV  512
        # self.conv11 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

        # # 3*3 CONV  512
        # self.conv12 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

        # # POOL
        # self.pool5 = torch.nn.MaxPool2d(kernel_size=2, stride=2)


        # Adaptive Average Pooling
        self.adaptive_pool = torch.nn.AdaptiveAvgPool2d((6, 8))

        # FC 4096
        self.fc1 = torch.nn.Linear(64 * 6 * 8, 512)

        # # FC 4096
        # self.fc2 = torch.nn.Linear(4096, 4096)

        # # FC 1000
        # self.fc3 = torch.nn.Linear(4096, 1000)

        # FC 10
        self.fc4 = torch.nn.Linear(512, 10)


    def forward(self, x):
        # 3*3 CONV  64
        x = self.conv1(x)
        x = self.batch_norm(x)
        x = torch.nn.functional.relu(x)

        # 3*3 CONV  64
        x = self.conv2(x)
        x = self.batch_norm2(x)
        x = torch.nn.functional.relu(x)

        # POOL
        x = self.pool(x)

        # 3*3 CONV  64
        x = self.conv3(x)
        x = self.batch_norm3(x)
        x = torch.nn.functional.relu(x)
        
        # 3*3 CONV  64
        x = self.conv4(x)
        x = self.batch_norm4(x)
        x = torch.nn.functional.relu(x)

        # POOL
        x = self.pool2(x)

        # # 3*3 CONV  64
        # x = self.conv5(x)
        # x = torch.nn.functional.relu(x)
            
        # # 3*3 CONV  64
        # x = self.conv6(x)
        # x = torch.nn.functional.relu(x)

        # # POOL
        # x = self.pool3(x)

        # # 3*3 CONV  512
        # x = self.conv7(x)
        # x = torch.nn.functional.relu(x)

        # # 3*3 CONV  512
        # x = self.conv8(x)
        # x = torch.nn.functional.relu(x)

        # # 3*3 CONV  512
        # x = self.conv9(x)
        # x = torch.nn.functional.relu(x)

        # # POOL
        # x = self.pool4(x)

        # # 3*3 CONV  512
        # x = self.conv10(x)
        # x = torch.nn.functional.relu(x)
        
        # # 3*3 CONV  512
        # x = self.conv11(x)
        # x = torch.nn.functional.relu(x)

        # # 3*3 CONV  512
        # x = self.conv12(x)
        # x = torch.nn.functional.relu(x)

        # # POOL
        # x = self.pool5(x)

        # FC 4096
        x = self.adaptive_pool(x)

        # Flatten
        x = torch.nn.Flatten()(x)

        x = self.fc1(x)
        x = torch.nn.functional.relu(x)

    
        # Dropout
        x = torch.nn.functional.dropout(x, p=0.5, training=self.training)

        # # FC 4096
        # x = self.fc2(x)
        # x = torch.nn.functional.relu(x)

        # # FC 1000
        # x = self.fc3(x)
        # x = torch.nn.functional.relu(x)

        # FC 10
        x = self.fc4(x)

        return x




