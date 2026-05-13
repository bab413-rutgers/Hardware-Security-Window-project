import cv2
from PIL import Image
from pycocotools.coco import COCO
import os
import time
import tracemalloc
from ultralytics import YOLO

#set directory path
dirname = os.path.dirname(__file__)

#load YOLO model
model = YOLO("yolo26n.pt")

#load COCO dataset
#load images
coco = COCO(os.path.join(dirname, 'COCO/annotations/instances_val2017.json'))
img_ids = coco.getImgIds()[:50] 

#start timer
start = time.perf_counter()

#start memory tracker
tracemalloc.start()

#Run Model on image
for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]

        #send image to be processed then merge detections
        image = cv2.imread(os.path.join(dirname, f"COCO/val2017/{img_info['file_name']}"))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = model.predict(source=image, save=True, save_txt=True)
        
#record and print memory usage for windowing
current, peak = tracemalloc.get_traced_memory()
print(f"Current Memory Usage: {current} \nPeak Memory Usage: {peak} ")
tracemalloc.stop()

#end timer once all detections are receieved and merged
end = time.perf_counter()

print("Time to run in seconds: ",(end - start))

for result in results:
    result.show()