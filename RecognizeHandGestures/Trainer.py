import torch
from PIL import Image
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms

# import the model class from RecognizeHandGestures.py
from RecognizeHandGestures import RecognizeHandGesturesNet

def main():
    train_tf = transforms.Compose([
    transforms.RandomResizedCrop((216, 288), scale=(0.7, 1.0)),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((216, 288)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


    # load all dataset
    train_full = ImageFolder('Dataset/Training/', transform=train_tf)
    eval_full  = ImageFolder('Dataset/Training/', transform=eval_tf)

    # split dataset into training and validation and test sets
    n=len(train_full)
    n_train = int(n*0.7)
    n_val = int(n*0.15)
    n_test = n - n_train - n_val

    g = torch.Generator().manual_seed(42)
    idx = torch.randperm(len(train_full), generator=g).tolist()
    train_dataset = torch.utils.data.Subset(train_full, idx[:n_train])
    val_dataset   = torch.utils.data.Subset(eval_full,  idx[n_train:n_train+n_val])
    test_dataset  = torch.utils.data.Subset(eval_full,  idx[n_train+n_val:])

    trainloader = DataLoader(train_dataset, batch_size=60, shuffle=True, num_workers=2)   
    valloader = DataLoader(val_dataset, batch_size=60, shuffle=False, num_workers=2)
    testloader = DataLoader(test_dataset, batch_size=60, shuffle=False, num_workers=2)

    print(train_full.classes)
    print(train_full.class_to_idx)

    image, label = train_dataset[0]
    print(train_full.classes[label])

    # move to GPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')

    model = RecognizeHandGesturesNet().to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
    previous_fc4_weights = model.fc4.weight.detach().clone()
    fc4_sample_points = {
        "top-left": (0, 0),
        "middle": (2, 200),
        "bottom-right": (4, 500),
    }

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


    for epoch in range(400):  # loop over the dataset multiple times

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

            running_loss += loss.item() * inputs.size(0)


        # Evaluate on validation set
        train_loss = running_loss / len(train_dataset)
        val_loss, val_accuracy = evaluate(valloader)
        print(
            f"Epoch {epoch + 1}, Train Loss: {train_loss:.4f}, "
            f"Validation Loss: {val_loss:.4f}, "
            f"Validation Accuracy: {val_accuracy:.4f}"
        )
        current_fc4_weights = model.fc4.weight.detach()
        max_weight_change = (
            current_fc4_weights - previous_fc4_weights
        ).abs().max().item()
        print(f"Max fc4 weight change this epoch: {max_weight_change:.8g}")
        sampled_weights = ", ".join(
            f"{name}={current_fc4_weights[index].item():.8g}"
            for name, index in fc4_sample_points.items()
        )
        print(f"Epoch {epoch + 1} sampled fc4 weights: {sampled_weights}")
        previous_fc4_weights = current_fc4_weights.clone()


    # Run after training is complete
    test_loss, test_accuracy = evaluate(testloader)
    print(f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}')

    # Save the model
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": train_full.classes,
    }, 'Models/hand_gesture_model.pth')
    print("Model saved as Models/hand_gesture_model.pth")


# main function
if __name__ == "__main__":
    main()



