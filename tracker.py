import cv2
import numpy as np
import math
import time
videoPath = "video.mov"
outputPath = "TrackerVideoFinal.mp4"
useCamera = False

#Green color range in HSV.
minHue = 50
maxHue = 90
minSat = 115
maxSat = 255

#Brightness settings that help with finding LEDs.
lowVal = 55
percentileVal = 95
multiplierVal = 0.52

#Blob size and shape limits, removes what's too small, or not round enough.
minArea = 15
maxArea = 1300
minRoundness = 0.15

sizeROI = 185
maxLost = 20
dotSmooth = 0.40
centerZone = 45
deadZone = 25

#colors
radiusBlue = 4
thicknessBlue = 2
radiusRed = 4
thicknessRed = -1

showPreview = True
showMask = False


#This checks how round a blob is, with a perfect value of 1 and bad shape of 0.
def getCircularity(shapeOutline):
    area = cv2.contourArea(shapeOutline)
    perimeter = cv2.arcLength(shapeOutline, True)
    if perimeter == 0:
        return 0.0
    return (4.0 * math.pi * area) / (perimeter * perimeter)


#Makes the search bo around the last center LED, also makes sure the box doesn't go outside frame.
def getROI(centerX, centerY, screenWidth, screenHeight, halfBox):
    leftEdge = max(0, int(centerX - halfBox))
    topEdge = max(0, int(centerY - halfBox))
    rightEdge = min(screenWidth, int(centerX + halfBox))
    bottomEdge = min(screenHeight, int(centerY + halfBox))
    return leftEdge, topEdge, rightEdge, bottomEdge


#Chooses which LED is Center
def pickCenter(pointsList, prevCenter):
    pointsArray = np.array(pointsList, dtype=np.float32)

    #If this is the first frame, then there is no older center, so program finds average of all LED's
    #Led closest to that average point is picked.
    if prevCenter is None:
        groupMiddle = np.mean(pointsArray, axis=0)
        distToMiddle = np.linalg.norm(pointsArray - groupMiddle, axis=1)
        closestDot = int(np.argmin(distToMiddle))
        return pointsList[closestDot]

    #If old center is known, choose LED closest to the older center.
    oldCenter = np.array(prevCenter, dtype=np.float32)
    distToOldCenter = np.linalg.norm(pointsArray - oldCenter, axis=1)
    bestMatch = int(np.argmin(distToOldCenter))

    #Only accepts if its close enough, prevents random jumping.
    if distToOldCenter[bestMatch] <= centerZone:
        return pointsList[bestMatch]
    return None


#Converts image from BGR To HSV cause it makes it easier to detect green.
def makeMask(image):
    imageHSV = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    brightnessLayer = imageHSV[:, :, 2]

    #Finds a high brightness value in the image.
    topBrightness = np.percentile(brightnessLayer, percentileVal)
    cutoff = int(topBrightness * multiplierVal)
    dynamicBrightness = max(cutoff, lowVal)

    #GREEN LED color change.
    lowestGreenAllowed = np.array([minHue, minSat, dynamicBrightness], dtype=np.uint8)
    highestGreenAllowed = np.array([maxHue, maxSat, 255], dtype=np.uint8)

    #Makes a mask (Black and White). 
    maskBW = cv2.inRange(imageHSV, lowestGreenAllowed, highestGreenAllowed)

    #Cleans tiny gaps.
    pixelBrush = np.ones((2, 2), np.uint8)
    cleanMask = cv2.morphologyEx(maskBW, cv2.MORPH_CLOSE, pixelBrush, iterations=1)

    return cleanMask


#Finds white shapes in the black and white mask.
def findPoints(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    validPoints = []

    for shape in contours:
        area = cv2.contourArea(shape)
        if area < minArea or area > maxArea:
            continue

            #Check if blob is round enough.
        if getCircularity(shape) < minRoundness:
            continue
        #Find the center of the blob.
        shapeData = cv2.moments(shape)
        if shapeData["m00"] == 0:
            continue

        centerX = int(shapeData["m10"] / shapeData["m00"])
        centerY = int(shapeData["m01"] / shapeData["m00"])
        validPoints.append((centerX, centerY))

    return validPoints


#Opens video file or camera
videoStream = cv2.VideoCapture(0 if useCamera else videoPath)
if not videoStream.isOpened():
    raise RuntimeError("Could not open video source")



screenWidth = int(videoStream.get(cv2.CAP_PROP_FRAME_WIDTH))
screenHeight = int(videoStream.get(cv2.CAP_PROP_FRAME_HEIGHT))
totalFrames = int(videoStream.get(cv2.CAP_PROP_FRAME_COUNT))
fps = videoStream.get(cv2.CAP_PROP_FPS)

#If for some reason fps cant be read, use 30.
if fps <= 0 or np.isnan(fps):
    fps = 30.0

#Saves the video.
videoWriter = cv2.VideoWriter(outputPath, cv2.VideoWriter_fourcc(*"mp4v"), fps, (screenWidth, screenHeight))
if not videoWriter.isOpened():
    raise RuntimeError("Could not open output writer")


#Create preview window if its True.
if showPreview:
    cv2.namedWindow("Tracker", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Tracker", min(1600, screenWidth), min(900, screenHeight))


lastCenter = None   #Stores last known center.
lostCount = 0       #Counts how many frames its been unsure of.
frameCount = 0             
startTime = time.time()

print("Keys: m = Toggle Mask | v = Toggle Preview | q = Quit")

while True:
    readSuccess, videoFrame = videoStream.read()
    if not readSuccess:
        break
    frameCount += 1

    #Seach full frame if not found a center.
    if lastCenter is None:
        searchArea = videoFrame.copy()
        offsetX, offsetY = 0, 0
    #Search near center if its known. Makes program faster.
    else:
        halfBox = sizeROI // 2
        leftEdge, topEdge, rightEdge, bottomEdge = getROI(lastCenter[0], lastCenter[1], screenWidth, screenHeight, halfBox)
        searchArea = videoFrame[topEdge:bottomEdge, leftEdge:rightEdge]
        offsetX, offsetY = leftEdge, topEdge

    localMask = makeMask(searchArea)
    localPoints = findPoints(localMask)
    
    #Converts local ROI points to full frame.
    points = [(dot[0] + offsetX, dot[1] + offsetY) for dot in localPoints]
    activeMask = localMask

    #If ROI fails, try the full frame. Helps with recovery.
    if len(points) < 2 and lastCenter is not None:
        fullMask = makeMask(videoFrame)
        fallbackPoints = findPoints(fullMask)
        if len(fallbackPoints) > 0:
            points = fallbackPoints
        activeMask = cv2.resize(fullMask, (0, 0), fx=0.2, fy=0.2)

    stableCenter = None
    if len(points) >= 5:
        rawCenter = pickCenter(points, lastCenter)
        if rawCenter is not None:
            if lastCenter is None:
                stableCenter = rawCenter

            #Helps with the smoothness of the center movement.
            else:
                smoothX = int((dotSmooth * rawCenter[0]) + ((1 - dotSmooth) * lastCenter[0]))
                smoothY = int((dotSmooth * rawCenter[1]) + ((1 - dotSmooth) * lastCenter[1]))
                stableCenter = (smoothX, smoothY)

    #If fewer than 5 are visible, keep the old center for a short time, helps during overlap.
    elif len(points) >= 3 and lastCenter is not None:
        stableCenter = lastCenter

    #Draws the tracking circles.
    if stableCenter is not None:
        lastCenter = stableCenter
        lostCount = 0

        #Side LEDs are points that are not as close to center.
        cornerCandidates = [dot for dot in points if math.dist(dot, stableCenter) > deadZone]

        #Sort side LEDs by distance from center.
        cornerCandidates.sort(key=lambda dot: math.dist(dot, stableCenter))

        for corner in cornerCandidates[:4]:
            cv2.circle(videoFrame, corner, radiusBlue, (255, 0, 0), thicknessBlue)

        cv2.circle(videoFrame, lastCenter, radiusRed, (0, 0, 255), thicknessRed)
    #If no stable center, then draw what was detected.
    else:
        lostCount += 1
        for dot in points:
            cv2.circle(videoFrame, dot, radiusBlue, (255, 0, 0), thicknessBlue)

        if lastCenter is not None and lostCount < maxLost:
            cv2.circle(videoFrame, lastCenter, radiusRed, (0, 0, 255), thicknessRed)
        elif lostCount >= maxLost:
            lastCenter = None


    visibleCount = len(points)

    #Shows the tracking status, the missing LED flag, and Lost count on the bottom.
    if visibleCount >= 5:
        cv2.putText(videoFrame, "TRACKING: 5/5 LEDs", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 0), 2)
    else:
        cv2.putText(videoFrame, f"WARNING: ONLY {visibleCount}/5 LEDs", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)

    if lostCount > 0:
        if (frameCount // 10) % 2 == 0:
            cv2.putText(videoFrame, f"Lost: {lostCount}", (180, screenHeight - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        cv2.putText(videoFrame, "Lost: 0", (180, screenHeight - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


    #If both preview and mask are on, show the mask top right corner.
    if showPreview and showMask:
        minimapColor = cv2.cvtColor(activeMask, cv2.COLOR_GRAY2BGR)
        mapHeight, mapWidth = minimapColor.shape[:2]
        videoFrame[0:mapHeight, screenWidth-mapWidth:screenWidth] = minimapColor

    videoWriter.write(videoFrame)

    if showPreview:
        cv2.imshow("Tracker", videoFrame)

    #Keyboard Controls.
    pressedKey = cv2.waitKey(1) & 0xFF
    if pressedKey == ord('q'):
        break
    elif pressedKey == ord('m'):
        showMask = not showMask
    elif pressedKey == ord('v'):
        showPreview = not showPreview
        if not showPreview:
            cv2.destroyWindow("Tracker")
        else:
            cv2.namedWindow("Tracker", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Tracker", min(1600, screenWidth), min(900, screenHeight))

    if frameCount % 120 == 0:
        elapsedTime = time.time() - startTime
        currentFPS = frameCount / elapsedTime if elapsedTime > 0 else 0.0
        print(f"Frame {frameCount}/{totalFrames} | Speed: {currentFPS:.1f} FPS")

videoStream.release()
videoWriter.release()
cv2.destroyAllWindows()

print(f"Done, saved as {outputPath}")