from sympy.printing.pretty.pretty_symbology import line_width

from ultralytics import YOLO

model = YOLO(r"results/yolo12n_cub200_250_2_874/weights/best.pt")

model.predict(
    source=r"datasets/CUB_200/val/images",
    save=True,
    show=False,
    name="predict_CUB_200_",
)