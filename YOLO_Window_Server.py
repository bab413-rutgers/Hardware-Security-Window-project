import torch
import grpc
import yolo_cloud_pb2
import yolo_cloud_pb2_grpc
import numpy as np
import cv2
import sys
import os
from ultralytics import YOLO
from concurrent import futures
from concurrent.futures import ThreadPoolExecutor

#NOTE: Code in this file has been made with the help of AI, model used was Chatgpt

class YoloService(yolo_cloud_pb2_grpc.YoloServiceServicer):
    def __init__(self):
        #Load model
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO("yolo26n.pt")

        #Warm up model
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model(dummy, device=self.device, verbose=False)

        print("Model warmed up")

    # Decode image from png
    def decode_image(self, image_bytes):
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            raise RuntimeError("Failed to decode image")

        return img

    # Run window through chosen image detection model
    def run_yolo_on_window(self, window):
        results = self.model(window, device=self.device, verbose=False)[0]
        boxes = results.boxes

        if boxes is None or len(boxes) == 0:
            return [], [], []

        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        labels = boxes.cls.cpu().numpy().astype(int)

        return xyxy, scores, labels

    def Detect(self, request, context):
        #Decode PNG
        img = self.decode_image(request.image)

        #Run YOLO
        boxes, scores, labels = self.run_yolo_on_window(img)

        #Convert to protobuf
        detections = []
        for b, s, l in zip(boxes, scores, labels):
            detections.append(
                yolo_cloud_pb2.Detection(
                    x1=float(b[0]),
                    y1=float(b[1]),
                    x2=float(b[2]),
                    y2=float(b[3]),
                    score=float(s),
                    label=int(l)
                )
            )

        # 4. Return response
        return yolo_cloud_pb2.WindowResponse(detections=detections)
    
def serve(port):
    #start server
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    yolo_cloud_pb2_grpc.add_YoloServiceServicer_to_server(YoloService(), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    print("Server Started")
    server.wait_for_termination()

if __name__ == "__main__":
        if len(sys.argv) != 2:
            print("No port arguement detected")
            sys.exit(1)
        if sys.argv[1].isnumeric():
            port = int(sys.argv[1])
            serve(port)
        else:
            print("Port arguement not a number")
            sys.exit(1)
        
        
        
