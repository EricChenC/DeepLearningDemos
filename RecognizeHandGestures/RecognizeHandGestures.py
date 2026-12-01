import torch
from PIL import Image
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms

def main():
    class RecognizeHandGesturesNet(torch.nn.Module):
        def __init__(self):
            super(RecognizeHandGesturesNet, self).__init__()
            # 3*3 CONV  64
            self.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)

            # 3*3 CONV  64
            self.conv2 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

            # POOL
            self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)

            # 3*3 CONV  64
            self.conv3 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
            
            # 3*3 CONV  64
            self.conv4 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

            # POOL
            self.pool2 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

            # 3*3 CONV  64
            self.conv5 = torch.nn.Conv2d(64, 512, kernel_size=3, stride=1, padding=1)
            
            # 3*3 CONV  64
            self.conv6 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

            # POOL
            self.pool3 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

            # 3*3 CONV  512
            self.conv7 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

            # 3*3 CONV  512
            self.conv8 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

            # 3*3 CONV  512
            self.conv9 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

            # POOL
            self.pool4 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

            # 3*3 CONV  512
            self.conv10 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

            # 3*3 CONV  512
            self.conv11 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

            # 3*3 CONV  512
            self.conv12 = torch.nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

            # POOL
            self.pool5 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

            # FC 4096
            self.fc1 = torch.nn.Linear(512 * 6 * 9, 4096)

            # FC 4096
            self.fc2 = torch.nn.Linear(4096, 4096)

            # FC 1000
            self.fc3 = torch.nn.Linear(4096, 1000)

            # FC 10
            self.fc4 = torch.nn.Linear(1000, 10)


        def forward(self, x):
            # 3*3 CONV  64
            x = self.conv1(x)
            x = torch.nn.functional.relu(x)

            # 3*3 CONV  64
            x = self.conv2(x)
            x = torch.nn.functional.relu(x)

            # POOL
            x = self.pool(x)

            # 3*3 CONV  64
            x = self.conv3(x)
            x = torch.nn.functional.relu(x)
            
            # 3*3 CONV  64
            x = self.conv4(x)
            x = torch.nn.functional.relu(x)

            # POOL
            x = self.pool2(x)

            # 3*3 CONV  64
            x = self.conv5(x)
            x = torch.nn.functional.relu(x)
                
            # 3*3 CONV  64
            x = self.conv6(x)
            x = torch.nn.functional.relu(x)

            # POOL
            x = self.pool3(x)

            # 3*3 CONV  512
            x = self.conv7(x)
            x = torch.nn.functional.relu(x)

            # 3*3 CONV  512
            x = self.conv8(x)
            x = torch.nn.functional.relu(x)

            # 3*3 CONV  512
            x = self.conv9(x)
            x = torch.nn.functional.relu(x)

            # POOL
            x = self.pool4(x)

            # 3*3 CONV  512
            x = self.conv10(x)
            x = torch.nn.functional.relu(x)
            
            # 3*3 CONV  512
            x = self.conv11(x)
            x = torch.nn.functional.relu(x)

            # 3*3 CONV  512
            x = self.conv12(x)
            x = torch.nn.functional.relu(x)

            # POOL
            x = self.pool5(x)

            # FC 4096
            x = x.view(-1, 512 * 6 * 9)
            x = self.fc1(x)
            x = torch.nn.functional.relu(x)

            # FC 4096
            x = self.fc2(x)
            x = torch.nn.functional.relu(x)

            # FC 1000
            x = self.fc3(x)
            x = torch.nn.functional.relu(x)

            # FC 10
            x = self.fc4(x)

            return x

    transform = transforms.Compose([
        transforms.Resize((216, 288)),
        transforms.ToTensor(),
    ])

    # load training dataset
    train_dataset = ImageFolder(root='Training/', transform=transform)

    # load Validation dataset
    val_dataset = ImageFolder(root='Validation/', transform=transform)

    # load test dataset
    test_dataset = ImageFolder(root='Test/', transform=transform)


    trainloader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)   
    valloader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)
    testloader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=2)

    print(train_dataset.classes)  # ['gesture1', 'gesture2', 'gesture3', 'gesture4', 'gesture5', 'gesture6', 'gesture7', 'gesture8', 'gesture9', 'gesture10'] 
    print(train_dataset.class_to_idx)  # {'gesture1': 0, 'gesture2': 1, 'gesture3': 2, 'gesture4': 3, 'gesture5': 4, 'gesture6': 5, 'gesture7': 6, 'gesture8': 7, 'gesture9': 8, 'gesture10': 9}    

    image, label = train_dataset[0]
    print(train_dataset.classes[label])  # gesture1

    # move to GPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')

    model = RecognizeHandGesturesNet().to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    def evaluate(loader):
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in loader:
                # move to GPU
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                total_loss += loss.item() * labels.size(0)
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                total += labels.size(0)

        return total_loss / total, correct / total


    for epoch in range(500):  # loop over the dataset multiple times

        running_loss = 0.0
        model.train()

        for i, data in enumerate(trainloader, 0):
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data

            # wrap them in Variable
            inputs, labels = Variable(inputs), Variable(labels)

            # move to GPU
            inputs, labels = inputs.to(device), labels.to(device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            if i % 2000 == 1999:    # print every 2000 mini-batches
                print('[%d, %5d] loss: %.3f' %
                    (epoch + 1, i + 1, running_loss / 2000))
                running_loss = 0.0

        # Evaluate on validation set
        val_loss, val_accuracy = evaluate(valloader)
        print(f'Epoch {epoch + 1}, Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}')


    # Run after training is complete
    test_loss, test_accuracy = evaluate(testloader)
    print(f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}')


# main function
if __name__ == "__main__":
    main()

    # # Save the model
    # torch.save(model.state_dict(), 'hand_gesture_model.pth')
    # print("Model saved as hand_gesture_model.pth")

