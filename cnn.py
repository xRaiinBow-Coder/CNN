import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader



#checking if the gpu is avaliable
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

#prepares the mnist dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

TrainDataset = datasets.MNIST(
    root= "./data",
    train= True,
    download= True,
    transform= transform
)

TestDataset = datasets.MNIST(
    root= "./data",
    train= False,
    download= True,
    transform= transform
)

#Loading the data in batches of 128 and shuffles randomly but test data kept the same
TrainLoader = DataLoader(TrainDataset, batch_size=128, shuffle=True)   #Batch size could be too big
TestLoader = DataLoader(TestDataset, batch_size=128, shuffle=False)

image, labels = next(iter(TrainLoader))
plt.figure(figsize=(15,5))

#Displaying 15 images from the MNIST batch with labels
for i in range(15):
    plt.subplot(3,5, i+1)
    plt.imshow(image[i][0], cmap="viridis")
    plt.title(labels[i].item())
    plt.axis("on")
plt.savefig("batch.png")
plt.show()

#Simple CNN with one layers
class CNNOne(nn.Module):
    def __init__(self):
        super(CNNOne, self).__init__()

        self.convolution = nn.Conv2d(1, 16, 5)
        self.poolingLayer = nn.MaxPool2d(2, 2)

        self.FullyConnected = nn.Linear(16 * 12 * 12, 64) 
        self.output = nn.Linear(64, 10) #converts the 64 to 10 for digit predication
    
    def forward(self, x):

        x = self.poolingLayer(torch.relu(self.convolution(x)))
        x = x.view(-1, 16 * 12 * 12)
        x = torch.relu(self.FullyConnected(x))
        x = self.output(x)

        return x

#Advanced CNN model with three convolutional layers, batch normalization, pooling and dropout.
class CNNTwo(nn.Module):
    def __init__(self):
        super(CNNTwo, self).__init__()

        self.convolution1 = nn.Conv2d(1, 32, 3)
        self.convolution2 = nn.Conv2d(32, 64, 3)
        self.convolution3 = nn.Conv2d(64, 64, 3)

        self.Batch1 = nn.BatchNorm2d(32)
        self.Batch2 = nn.BatchNorm2d(64)
        self.Batch3 = nn.BatchNorm2d(64)

        self.poolingLayer = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.2)

        self.FullyConnected = nn.Linear(64 * 3 * 3, 256)
        self.output = nn.Linear(256, 10)

    def forward(self, x):
        x = self.poolingLayer(torch.relu(self.Batch1(self.convolution1(x))))
        x = self.poolingLayer(torch.relu(self.Batch2(self.convolution2(x))))
        x = torch.relu(self.Batch3(self.convolution3(x)))

        x = x.view(-1, 64 * 3 * 3)

        x = torch.relu(self.FullyConnected(x))
        x = self.dropout(x)
        x = self.output(x)

        return x

        
def trainModel(model, trainLoader, valLoader, epochs=5):
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    trainLosses = []
    valLosses = []
    trainAccuracies = []
    valAccuracies = []
    bestValAccuracy = []


    for e in range(epochs): #training the model with one epoch
        model.train()

        runningLoss = 0
        correct = 0
        total = 0

        for images, labels in trainLoader: 
            images = images.to(device)
            labels = labels.to(device)

            #this section is for making predictions, computing the loss, updating the model and couting correct predictions. 
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            runningLoss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        trainLoss = runningLoss / len(trainLoader)
        trainAccuracy = 100 * correct / total

        model.eval()

        valLossTotal = 0
        valCorrect = 0
        valTotal = 0

        #validation loss and counting correct predication for validation accuracy 
        with torch.no_grad():
            for images, labels in valLoader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                valLossTotal += loss.item()
                _, predicted = torch.max(outputs, 1)
                valTotal += labels.size(0)
                valCorrect += (predicted == labels).sum().item()

        valLoss = valLossTotal / len(valLoader)
        valAccuracy = 100 * valCorrect / valTotal

        trainLosses.append(trainLoss)
        valLosses.append(valLoss)
        trainAccuracies.append(trainAccuracy)
        valAccuracies.append(valAccuracy)

        print(
            f"Epoch [{e + 1}/{epochs}] "
            f"Train Loss: {trainLoss:.4f}, "
            f"Train Acc: {trainAccuracy:.2f}%, "
            f"Val Loss: {valLoss:.4f}, "
            f"Val Acc: {valAccuracy:.2f}%"
        )

    history = {
        "trainLosses": trainLosses,
        "valLoss": valLosses,
        "trainAccuracies": trainAccuracies,
        "valAccuracies": valAccuracies,
        "bestValAccuracy": bestValAccuracy,
    }

    return model, history

results = {}

models = {
    "basic" : CNNOne(),   #Both cnn models for training
    "Advanced": CNNTwo(),
}
for name, model in models.items():
    print(f"\nTraining {name}")

    #training a model to 5 epochs, then returning the history with the model
    trained_model, history = trainModel(
        model,
        TrainLoader,
        TestLoader,
        epochs=5
    )
    results[name] = {
        "model": trained_model,
        "history": history,
        "accuracy": max(history["valAccuracies"])
    }
bestModelName = max(
    results,
    key=lambda name: results[name]["accuracy"]
)

bestModel = results[bestModelName]["model"]

print(f"Best model: {bestModelName}")
print(f"Best validation accuracy: {results[bestModelName]['accuracy']:.2f}%")

for name, data in results.items():

    model = data["model"]
    model.eval()
    testCorrect = 0
    testTotal = 0

    #evaluation the model to calculte test accuracy 
    with torch.no_grad():
        for images, labels in TestLoader:

            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            testTotal += labels.size(0)
            testCorrect += (predicted == labels).sum().item()
    testAccuracy = 100 * testCorrect / testTotal
    print(f"{name} Test Accuracy: {testAccuracy:.2f}%")


basicCNN = results["basic"]["accuracy"]
AdvancedCNN = results["Advanced"]["accuracy"]

if AdvancedCNN > basicCNN:
    print(f"Advanced did better by {AdvancedCNN - basicCNN:.2f}")
else:
    print(f"basic did better by {basicCNN - AdvancedCNN:.2f}")


plt.figure(figsize=(10, 5))
plt.plot(results["basic"]["history"]["trainLosses"], label = "basic train loss")
plt.plot(results["basic"]["history"]["valLoss"], label = "basic val loss")
plt.plot(results["Advanced"]["history"]["trainLosses"], label = "Advanced train loss")
plt.plot(results["Advanced"]["history"]["valLoss"], label = "Advanced val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig("loss_curves.png")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(results["basic"]["history"]["trainAccuracies"], label = "basic train Accuracy")
plt.plot(results["basic"]["history"]["valAccuracies"], label = "basic val Accuracies")
plt.plot(results["Advanced"]["history"]["trainAccuracies"], label = "Advanced train Accuracies")
plt.plot(results["Advanced"]["history"]["valAccuracies"], label = "Advanced val Accuracies")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)

plt.savefig("accuracy_curves.png")
plt.show()