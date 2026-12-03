
import torch
from PIL import Image
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms

# import the model class from RecognizeHandGestures.py
from RecognizeHandGestures import RecognizeHandGesturesNet


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(
    "Models/hand_gesture_model.pth",
    map_location=device,
    weights_only=True,
)

model = RecognizeHandGesturesNet().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

transform = transforms.Compose([
    transforms.Resize((216, 288)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

image = Image.open("Predict/l_5.jpg").convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)

with torch.inference_mode():
    class_index = model(input_tensor).argmax(dim=1).item()

print(checkpoint["classes"][class_index])