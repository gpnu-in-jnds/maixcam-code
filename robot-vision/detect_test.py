from maix import app, image, camera, display, nn

MODEL_PATH = "/root/cora/models/model-321293.maixcam/model_321293.mud"

yolo = nn.YOLOv5(MODEL_PATH)
cam = camera.Camera(yolo.input_width(), yolo.input_height())
screen = display.Display()

while not app.need_exit():
    img = cam.read()
    objs = yolo.detect(img)

    for obj in objs:
        label = yolo.labels[obj.class_id]
        img.draw_rect(obj.x, obj.y, obj.w, obj.h, image.COLOR_RED)
        img.draw_string(obj.x, obj.y, label)

    screen.show(img)
