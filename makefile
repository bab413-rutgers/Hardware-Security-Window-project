
install:
	git lfs pull
	unzip COCO/annotations_trainval2017.zip -d ./COCO/
	unzip COCO/val2017.zip -d ./COCO/
	python3 -m venv .venv
	./.venv/bin/pip install torch
	./.venv/bin/pip install opencv-python
	./.venv/bin/pip install grpcio
	./.venv/bin/pip install grpcio-tools
	./.venv/bin/pip install ultralytics
	./.venv/bin/pip install pycocotools
	./.venv/bin/pip install torchvision
