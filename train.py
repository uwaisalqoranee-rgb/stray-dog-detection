from ultralytics import YOLO

def main():
    # Load YOLOv12 small model
    model = YOLO('yolo12s.pt')

    # Train the model
    results = model.train(
        data=r"C:\Users\Benimaru Shinmon\Desktop\UPM\CCSE\SEM 7\AI\ASSIGMENT AI\Mini Project\data.yaml",
        epochs=200,
        imgsz=640,
        batch=8,          # Adjust if you get memory errors (try 4 or 6)
        device=0,         # Use GPU
        workers=4,        # Number od Data Loader workers
        patience=50,      # Stop training if no improvement for 50 epochs
        augment=True,     
        mosaic=1.0,     
        mixup=0.1,
        copy_paste = 0.1,
        degrees=10.0, 
        conf=0.25,        
        save=True,
        project='runs/detect',
        name='stray_dog_yolo12s'
    )

    print("Training complete!")
    print(f"Best model saved at: runs/detect/stray_dog_yolo12s/weights/best.pt")
if __name__ == '__main__':
    main()
