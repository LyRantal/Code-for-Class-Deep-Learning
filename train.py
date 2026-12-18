from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"yolo12n.pt")

    model.train(
        data=r"cub200.yaml",
        epochs=250,
        batch=-1,
        imgsz=640,
        workers=4,
        cache='ram',
        project="results",
        name="yolo12n_cub200_250",
        save=True,
        save_period=1,
        #resume=True
    )