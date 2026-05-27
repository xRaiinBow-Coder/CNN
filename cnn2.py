import os
import math
import glob
import torch
import torchvision
import numpy as np
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou


baseDir = r"C:\Users\User\Desktop\DeepLearning"
outputDir = "outputs_task2_kitti"
os.makedirs(outputDir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)


classMap = {"Car": 1, "Pedestrian": 2, "Cyclist": 3}
classId = {1: "Car", 2: "Pedestrian", 3: "Cyclist"}

#configurations for the models
numClasses = 4
epochs = 5
batchSize = 10
confThreshold = 0.3
iouThreshold = 0.5

imageW = 1280
imageH = 720


def findPath(folder, parts):
    results = glob.glob(os.path.join(folder, "**", *parts), recursive=True)

    if len(results) == 0:
        raise FileNotFoundError(f"Could not find {parts} inside {folder}")

    return results[0]

#Collecting the file paths for each sequence
def makeSequence(videoFolder):
    folder = os.path.join(baseDir, videoFolder)

    return {
        "name": videoFolder,
        "imageDir": findPath(folder, ["image_02", "data"]),
        "tracklet": findPath(folder, ["tracklet_labels.xml"]),
        "cam": findPath(folder, ["calib_cam_to_cam.txt"]),
        "velo": findPath(folder, ["calib_velo_to_cam.txt"])
    }

#lost containng the data information 
sequenceData = [
    makeSequence("VideoEight"),
    makeSequence("Video14"),
    makeSequence("Video15"),
    makeSequence("Video18"),
    makeSequence("VideoThree")
]

print("\nLoaded Sequences:")
for seq in sequenceData:
    print(seq["name"], seq["imageDir"])


def calibration(path):
    data = {}

    with open(path, "r") as file:
        for line in file:
            if ":" not in line:
                continue

            key, value = line.split(":", 1)

            try:
                data[key] = np.array([float(x) for x in value.split()])
            except ValueError:
                pass

    return data

#creates and returns 3x3 rotation matrix for the z axis
def rotationZ(angle):
    cosValue = math.cos(angle)
    sinValue = math.sin(angle)

    return np.array([
        [cosValue, -sinValue, 0],
        [sinValue, cosValue, 0],
        [0, 0, 1]
    ])

#3d corner coordinates of a bounding box, with z axis rotation using yaw angle.
def create3dBox(h, w, l, x, y, z, yaw):
    corners = np.array([
        [l / 2, w / 2, 0],
        [l / 2, -w / 2, 0],
        [-l / 2, -w / 2, 0],
        [-l / 2, w / 2, 0],
        [l / 2, w / 2, h],
        [l / 2, -w / 2, h],
        [-l / 2, -w / 2, h],
        [-l / 2, w / 2, h],
    ]).T

    corners = rotationZ(yaw) @ corners
    corners += np.array([[x], [y], [z]])

    return corners


def projectBoxToImage(corners, p2, rectR, veloR, veloT):
    camPoints = veloR @ corners + veloT #covers the 3d box from lidar coords into camera coors
    camPoints = rectR @ camPoints

    if np.any(camPoints[2] <= 0):
        return None

    points = p2 @ np.vstack((camPoints, np.ones((1, 8))))
    points[0] /= points[2]
    points[1] /= points[2]

    #finding the minimum and maximum x/y coords for the boundix box to stay within boundries
    xMin = np.clip(points[0].min(), 0, imageW - 1)
    xMax = np.clip(points[0].max(), 0, imageW - 1)
    yMin = np.clip(points[1].min(), 0, imageH - 1)
    yMax = np.clip(points[1].max(), 0, imageH - 1)

    if xMax <= xMin or yMax <= yMin:
        return None

    return [xMin, yMin, xMax, yMax]


def parseAnnotations(seq):
    camCalibration = calibration(seq["cam"]) #calibration files loaded up for lidar and cam
    veloCalibration = calibration(seq["velo"])

    #reshaping the calibration data into projection, rotation and translation 
    p2 = camCalibration["P_rect_02"].reshape(3, 4)
    rectR = camCalibration["R_rect_02"].reshape(3, 3)
    veloR = veloCalibration["R"].reshape(3, 3)
    veloT = veloCalibration["T"].reshape(3, 1)

    root = ET.parse(seq["tracklet"]).getroot()
    annotation = {}

    for item in root.find("tracklets").findall("item"):
        objType = item.find("objectType").text

        if objType not in classMap:
            continue

        height = float(item.find("h").text)
        width = float(item.find("w").text)
        length = float(item.find("l").text)

        firstFrame = int(item.find("first_frame").text)
        poses = item.find("poses").findall("item")

        #creates a 3d box and projects it into the image as a 2d box
        for i, pose in enumerate(poses):
            frameId = firstFrame + i

            x = float(pose.find("tx").text)
            y = float(pose.find("ty").text)
            z = float(pose.find("tz").text)
            yaw = float(pose.find("rz").text)

            box3d = create3dBox(height, width, length, x, y, z, yaw)
            box2d = projectBoxToImage(box3d, p2, rectR, veloR, veloT)

            if box2d is None:
                continue

            annotation.setdefault(frameId, []).append({
                "box": box2d,
                "label": classMap[objType]
            })

    return annotation


allAnnotations = {}

for seq in sequenceData:
    ann = parseAnnotations(seq)
    allAnnotations[seq["name"]] = ann
    print(seq["name"], "annotated frames:", len(ann))

#building the dataset w
class KittiDataset(Dataset):
    def __init__(self, sequenceData, allAnnotations):
        self.samples = []

        #loops through the sequences and retrieves images with the annotations ofr that sequence
        for seq in sequenceData:
            imageDir = seq["imageDir"]
            seqName = seq["name"]
            seqAnnotations = allAnnotations[seqName]

            images = sorted([
                fileName for fileName in os.listdir(imageDir)
                if fileName.endswith(".png")
            ])

            #extracting fram id from filename
            for imageName in images:
                frameId = int(os.path.splitext(imageName)[0])
                objects = seqAnnotations.get(frameId, [])

                if len(objects) == 0:
                    continue

                self.samples.append({
                    "imagePath": os.path.join(imageDir, imageName),
                    "annotations": objects,
                    "sequence": seqName,
                    "frameId": frameId
                })

    def __len__(self):
        return len(self.samples)

    #converts the images to a tensor
    def __getitem__(self, idx):
        sample = self.samples[idx]

        image = Image.open(sample["imagePath"]).convert("RGB")
        image = F.to_tensor(image)

        boxList = []
        labelList = []

        for obj in sample["annotations"]:
            boxList.append(obj["box"])
            labelList.append(obj["label"])

        target = {
            "boxes": torch.tensor(boxList, dtype=torch.float32),
            "labels": torch.tensor(labelList, dtype=torch.int64),
            "image_id": torch.tensor([idx])
        }

        return image, target, sample["sequence"], sample["frameId"]


def collateFn(batch):
    images = []
    targets = []
    sequences = []
    frameIds = []

    for image, target, seq, frameId in batch:
        images.append(image)
        targets.append(target)
        sequences.append(seq)
        frameIds.append(frameId)

    return images, targets, sequences, frameIds


trainSequences = sequenceData[:3]
valSequences = sequenceData[3:4]
testSequences = sequenceData[4:]

#creatin sepeate training, validation and test datasets using KITT data sequences
trainData = KittiDataset(trainSequences, allAnnotations)
valData = KittiDataset(valSequences, allAnnotations)
testData = KittiDataset(testSequences, allAnnotations)

trainLoader = DataLoader(
    trainData,
    batch_size=batchSize,
    shuffle=True,
    collate_fn=collateFn,
    num_workers=0,
    pin_memory=True
)

valLoader = DataLoader(
    valData,
    batch_size=1,
    shuffle=False,
    collate_fn=collateFn,
    num_workers=0,
    pin_memory=True
)

testLoader = DataLoader(
    testData,
    batch_size=1,
    shuffle=False,
    collate_fn=collateFn,
    num_workers=0,
    pin_memory=True
)

print("\nDataset Sizes")
print("Train:", len(trainData))
print("Validation:", len(valData))
print("Test:", len(testData))


def visual(image, boxes, labels, title, filename, scores=None, gtBoxes=None, gtLabels=None):
    img = image.permute(1, 2, 0).cpu().numpy()

    plt.figure(figsize=(16, 9))
    plt.imshow(img)
    ax = plt.gca()
    
    #checks if ground truth boxes exist, the creates a dashed box with the object location
    if gtBoxes is not None:
        for boxItem, label in zip(gtBoxes, gtLabels):
            xMin, yMin, xMax, yMax = boxItem

            rect = plt.Rectangle(
                (float(xMin), float(yMin)),
                float(xMax - xMin),
                float(yMax - yMin),
                fill=False,
                linewidth=2,
                linestyle="--"
            )

            #adds the bounding box to a image with a label placed above with class name
            ax.add_patch(rect)

            ax.text(
                float(xMin),
                float(yMin) - 18,
                "GT " + classId.get(int(label), str(label)),
                fontsize=10,
                bbox=dict(facecolor="white", alpha=0.7)
            )

    #looping through predicted bounding boxes and labels
    for idx, (boxItem, label) in enumerate(zip(boxes, labels)):
        xMin, yMin, xMax, yMax = boxItem

        rect = plt.Rectangle(
            (float(xMin), float(yMin)),
            float(xMax - xMin),
            float(yMax - yMin),
            fill=False,
            linewidth=2
        )

        ax.add_patch(rect)

        #addomg predicted bounding boxes to the images and a label with the clas name aswell as a confidence score
        labelName = classId.get(int(label), str(label))

        if scores is not None:
            text = f"Pred {labelName} {float(scores[idx]):.2f}"
        else:
            text = labelName

        ax.text(
            float(xMin),
            float(yMin) - 5,
            text,
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.7)
        )

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()

    savePath = os.path.join(outputDir, filename)
    plt.savefig(savePath, bbox_inches="tight", dpi=150)
    plt.close()

    print("Saved:", savePath)

#saves the ground truth video sequence as a pdf 
print("\nSaving one ground-truth image from each sequence...\n")

for seq in sequenceData:
    seqDataset = KittiDataset([seq], allAnnotations)

    if len(seqDataset) == 0:
        continue

    image, target, seqName, frameId = seqDataset[0]

    visual(
        image=image,
        boxes=target["boxes"],
        labels=target["labels"],
        title=f"Ground Truth - {seqName}",
        filename=f"ground_truth_{seqName}.png"
    )

#creating a Faster R-CNN object detection model with the ResNet 50 fpn backbone
def buildModel(freezeBackbone=True, learningRate=0.001):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")

    inFeatures = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(inFeatures, numClasses)

    if freezeBackbone:
        for param in model.backbone.parameters():
            param.requires_grad = False

    model.to(device)

    #SGD optimizer which updates only the trainable model parameters
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=learningRate,
        momentum=0.8,
        weight_decay=0.005
    )

    return model, optimizer


def calculateLoss(model, loader):
    model.train()
    totalLoss = 0

    with torch.no_grad():
        for images, targets, sequences, frameIds in loader:
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [
                {k: v.to(device, non_blocking=True) for k, v in t.items()}
                for t in targets
            ]

            lossDictionary = model(images, targets)
            loss = sum(loss for loss in lossDictionary.values())
            totalLoss += loss.item()

    return totalLoss / max(1, len(loader))


def trainModel(model, optimizer, experimentName):
    trainLossHistory = []
    valLossHistory = []

    #training the object detection by processing batches of images and targets with one epoch
    for e in range(epochs):
        print(f"\n{experimentName} | Starting Epoch {e + 1}/{epochs}")

        model.train()
        totalLoss = 0

        for batchIndex, (images, targets, sequences, frameIds) in enumerate(trainLoader):
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [
                {k: v.to(device, non_blocking=True) for k, v in t.items()}
                for t in targets
            ]

            #computes the losses from the object detection model
            lossDictionary = model(images, targets)
            loss = sum(loss for loss in lossDictionary.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            totalLoss += loss.item()

        avgTrainLoss = totalLoss / max(1, len(trainLoader))
        avgValLoss = calculateLoss(model, valLoader)

        trainLossHistory.append(avgTrainLoss)
        valLossHistory.append(avgValLoss)

        print(
            f"Epoch {e + 1}/{epochs} "
            f"| Train Loss: {avgTrainLoss:.4f} "
            f"| Validation Loss: {avgValLoss:.4f}"
        )

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), trainLossHistory, marker="o", label="Train Loss")
    plt.plot(range(1, epochs + 1), valLossHistory, marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve - " + experimentName)
    plt.legend()
    plt.grid(True)

    lossPath = os.path.join(outputDir, "loss_curve_" + experimentName + ".png")
    plt.savefig(lossPath, bbox_inches="tight", dpi=150)
    plt.close()

    print("Saved loss curve:", lossPath)

    return trainLossHistory[-1], valLossHistory[-1]


def evaluateModel(model, loader):
    model.eval()

    classStats = {
        classId[i]: {
            "gt": 0,
            "pred": 0,
            "matched": 0,
            "iou_sum": 0.0
        }
        for i in classId.keys()
    }

    with torch.no_grad():
        for images, targets, sequences, frameIds in loader:
            images = [img.to(device, non_blocking=True) for img in images]
            predictions = model(images)

            #comparing prediction with annotations, also filtering using the confidence threshold and gets the valid predicted boxes and labels
            for prediction, target in zip(predictions, targets):
                gtBoxes = target["boxes"].cpu()
                gtLabels = target["labels"].cpu()

                scores = prediction["scores"].cpu()
                keep = scores >= confThreshold

                predBoxes = prediction["boxes"].cpu()[keep]
                predLabels = prediction["labels"].cpu()[keep]

                #evaluates predictions for each object class by seperating ground truth and predicted boxes, also computing IoU scores 
                for classNum, className in classId.items():
                    gtMask = gtLabels == classNum
                    predMask = predLabels == classNum

                    classGtBoxes = gtBoxes[gtMask]
                    classPredBoxes = predBoxes[predMask]

                    classStats[className]["gt"] += len(classGtBoxes)
                    classStats[className]["pred"] += len(classPredBoxes)

                    if len(classGtBoxes) == 0 or len(classPredBoxes) == 0:
                        continue

                    ious = box_iou(classPredBoxes, classGtBoxes)
                    bestIous = ious.max(dim=1).values

                    for iou in bestIous:
                        classStats[className]["iou_sum"] += float(iou)

                        if iou >= iouThreshold:
                            classStats[className]["matched"] += 1

    print("\nPer-Class Evaluation")
    print("-" * 80)

    totalGt = 0
    totalPred = 0
    totalMatched = 0
    totalIou = 0.0

    #calculating the precision, recall and avergae IoU fo reach object class
    for className, stats in classStats.items():
        gt = stats["gt"]
        pred = stats["pred"]
        matched = stats["matched"]
        iouSum = stats["iou_sum"]

        precision = matched / pred if pred > 0 else 0
        recall = matched / gt if gt > 0 else 0
        avgIou = iouSum / pred if pred > 0 else 0

        print(
            className,
            "| GT:", gt,
            "| Pred:", pred,
            "| Precision:", round(precision, 4),
            "| Recall:", round(recall, 4),
            "| Avg IoU:", round(avgIou, 4)
        )

        totalGt += gt
        totalPred += pred
        totalMatched += matched
        totalIou += iouSum

    #calculates the overall precision, recall and average IoU across all object classes
    overallPrecision = totalMatched / totalPred if totalPred > 0 else 0
    overallRecall = totalMatched / totalGt if totalGt > 0 else 0
    overallAvgIou = totalIou / totalPred if totalPred > 0 else 0

    print("\nOverall Evaluation")
    print("Precision:", round(overallPrecision, 4))
    print("Recall:", round(overallRecall, 4))
    print("Average IoU:", round(overallAvgIou, 4))

    return overallPrecision, overallRecall, overallAvgIou, classStats

#Three experiments with different backbone freezing settings
experiments = [
    {
        "name": "FrozenFast",
        "freezeBackbone": True,
        "learningRate": 0.001
    },
    {
        "name": "FrozenSlow",
        "freezeBackbone": True,
        "learningRate": 0.0005
    },
    {
        "name": "FineTune",
        "freezeBackbone": False,
        "learningRate": 0.0001
    }
]

experimentResults = []
bestModel = None
bestScore = -1

#runs through each experiment by building and training the model, then evaluates the performance 
for experiment in experiments:
    model, optimizer = buildModel(
        freezeBackbone=experiment["freezeBackbone"],
        learningRate=experiment["learningRate"]
    )

    finalTrainLoss, finalValLoss = trainModel(
        model,
        optimizer,
        experiment["name"]
    )

    print("\nEvaluation for", experiment["name"])
    precision, recall, avgIou, classStats = evaluateModel(model, testLoader)

    score = avgIou

    experimentResults.append({
        "name": experiment["name"],
        "trainLoss": finalTrainLoss,
        "valLoss": finalValLoss,
        "precision": precision,
        "recall": recall,
        "avgIou": avgIou
    })

    if score > bestScore:
        bestScore = score
        bestModel = model


print("\nExperiment Summary")

#prinint teh summary of each experiments results
for result in experimentResults:
    print(
        result["name"],
        "| Train Loss:", round(result["trainLoss"], 4),
        "| Val Loss:", round(result["valLoss"], 4),
        "| Precision:", round(result["precision"], 4),
        "| Recall:", round(result["recall"], 4),
        "| Avg IoU:", round(result["avgIou"], 4)
    )

model = bestModel


print("\nSaving predictions from best model on unseen test sequence...\n")

print("\nSaving one prediction from each sequence...\n")

model.eval()

#runs the trained model on the first sample from each sequence
with torch.no_grad():
    for seq in sequenceData:
        seqDataset = KittiDataset([seq], allAnnotations)

        if len(seqDataset) == 0:
            continue

        image, target, seqName, frameId = seqDataset[0]

        prediction = model([image.to(device, non_blocking=True)])[0]

        keep = prediction["scores"].cpu() >= confThreshold

        predBoxes = prediction["boxes"].cpu()[keep]
        predLabels = prediction["labels"].cpu()[keep]
        predScores = prediction["scores"].cpu()[keep]

        print(
            "Sequence:", seqName,
            "| Frame:", frameId,
            "| GT:", len(target["boxes"]),
            "| Predictions:", len(predBoxes)
        )

        visual(
            image=image,
            boxes=predBoxes,
            labels=predLabels,
            scores=predScores,
            gtBoxes=target["boxes"],
            gtLabels=target["labels"],
            title=f"Prediction vs GT - {seqName}",
            filename=f"prediction_{seqName}_{frameId}.png"
        )