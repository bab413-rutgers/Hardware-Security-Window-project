import torch
import os
import sys
import numpy as np
import cv2
import time
import tracemalloc
from ultralytics import YOLO
from torchvision.ops import nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

#NOTE: Code in this file has been made with the help of AI, model used was Chatgpt

# Convert to COCO format to use in evaluations
def to_coco_format(detections, image_id, cat_map):
    results = []

    #COCO has width and height
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        w = x2 - x1
        h = y2 - y1

        results.append({
            "image_id": image_id,
            "category_id": cat_map[int(d["category_id"])],
            "bbox": [x1, y1, w, h],
            "score": float(d["score"])
        })

    return results

# Window Image
# Number of Windows = (X_Res/window_size * Y_Res/window_size)
def window_image(image, window_size):
    H, W, C = image.shape

    windows = []
    coords = []

    for y in range(0, H, window_size):
        for x in range(0, W, window_size):

            window = image[y:y+window_size, x:x+window_size]

            padded = np.zeros((window_size, window_size, C), dtype=image.dtype)
            padded[:window.shape[0], :window.shape[1]] = window

            windows.append(padded)
            coords.append((x, y))

    return windows, coords

# Run Yolo on window
def run_yolo_on_window(model, window, device):
        results = model(window, device=device, verbose=False)[0]
        boxes = results.boxes

        if boxes is None or len(boxes) == 0:
            return [], [], []

        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        labels = boxes.cls.cpu().numpy().astype(int)

        return xyxy, scores, labels


# Window image and process with YOLO model
def run(model, image, window_size):
    device = next(model.parameters()).device

    windows, coords = window_image(image, window_size)

    all_boxes, all_scores, all_labels = [], [], []

    for window, (ox, oy) in zip(windows, coords):

        boxes, scores, labels = run_yolo_on_window(model, window, device)

        for b, s, l in zip(boxes, scores, labels):
            x1, y1, x2, y2 = b

            all_boxes.append([
                x1 + ox,
                y1 + oy,
                x2 + ox,
                y2 + oy
            ])

            all_scores.append(float(s))
            all_labels.append(int(l))

    return all_boxes, all_scores, all_labels


# Merge Results
def merge(boxes, scores, labels, iou=0.3):
    if len(boxes) == 0:
        return []

    boxes = torch.tensor(boxes)
    scores = torch.tensor(scores)
    labels = torch.tensor(labels)

    final = []

    for c in labels.unique():
        idx = labels == c

        b = boxes[idx]
        s = scores[idx]

        keep = nms(b, s, iou)

        for i in keep:
            final.append({
                "bbox": b[i].tolist(),
                "score": float(s[i]),
                "category_id": int(c)
            })

    return final

# Draw Results onto image
def draw(image, detections, yolo_idx_to_name):
    img = image.copy()

    #ensure image is in correct uint8 format
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    else:
        img = img.astype(np.uint8)

    #draw detections onto image
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        score = d["score"]
        cls = d["category_id"]

        label = f"{yolo_idx_to_name[cls]} {score:.2f}"

        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
        cv2.putText(img, label, (int(x1), int(y1)-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    return img


if __name__ == "__main__":

    dirname = os.path.dirname(__file__)

    #get user argurment for window_size(make sure it is a proper size)
    if len(sys.argv) != 2:
        print("No window size arguement detected")
        sys.exit(1)
    if sys.argv[1].isnumeric():
         window_size = int(sys.argv[1])
    else:
        print("Window size arguement not a number")
        sys.exit(1)

    # instaniate YOLO model
    model = YOLO("yolo26n.pt")

    #load COCO and ids
    coco = COCO(os.path.join(dirname, 'COCO/annotations/instances_val2017.json'))
    cats = coco.loadCats(coco.getCatIds())

    all_results = []

    #load 50 image ids from COCO
    img_ids = coco.getImgIds()[:50] 

    #create map for COCO ids to match YOLO indices
    cat_ids = coco.getCatIds()
    cat_map = {i: cat_ids[i] for i in range(len(cat_ids))}

    #create map for COCO ids to names for yolo classification
    cat_id_to_name = {cat['id']: cat['name'] for cat in cats}
    yolo_idx_to_name = {
        i: cat_id_to_name[cat_ids[i]]
        for i in range(len(cat_ids))
    }
   
    #start timer
    start = time.perf_counter()

    #start memory tracker
    tracemalloc.start()

    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]

        #send image to be processed then merge detections
        image = cv2.imread(os.path.join(dirname, f"COCO/val2017/{img_info['file_name']}"))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes, scores, labels = run(model, image, window_size)
        detections = merge(boxes, scores, labels)

        coco_results = to_coco_format(detections, img_id, cat_map)
        all_results.extend(coco_results)

    # Copy of image to draw on
    display_img = image.copy()

    #record and print memory usage for windowing
    current, peak = tracemalloc.get_traced_memory()
    print(f"Current Memory Usage: {current} \nPeak Memory Usage: {peak} ")
    tracemalloc.stop()

    #end timer once all detections are receieved and merged
    end = time.perf_counter()

    #draw detections onto image
    vis = draw(display_img, detections, yolo_idx_to_name)

    #print time to execute
    print("Time to run in seconds: ",(end - start))

    #Run COCO eval
    coco_dt = coco.loadRes(all_results)
    coco_eval = COCOeval(coco, coco_dt, iouType='bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    #display annotated image
    cv2.imshow("result", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
