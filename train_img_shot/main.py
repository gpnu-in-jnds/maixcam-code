from maix import camera, fs, time, touchscreen, display, image

cam = camera.Camera(640, 480)
screen = display.Display()
touch = touchscreen.TouchScreen()

# camera conf
CAM_W: int = 640
CAM_H: int = 480

# 可拍摄的数据集列表（点左下角按钮按顺序切换）
BATCHES: list[str] = [
    "red_ball",
    "blue_ball",
    "green_ball",
    "hostage_1",
    "hostage_2",
    "hostage_3",
    "barrel"
]

# circle button conf (右侧: 拍照)
BTN_CR: int = 60
BTN_CX: int = screen.width() - BTN_CR
BTN_CY: int = int(screen.height() / 2)

# switch button conf (左下角: 切换数据集)
SW_CR: int = 40
SW_MARGIN: int = 10
SW_CX: int = SW_CR + SW_MARGIN
SW_CY: int = screen.height() - SW_CR - SW_MARGIN

# button state
is_btn_pressed: bool = False
is_sw_pressed: bool = False

# train image save path
data_path_base: str = "/root/train_data"
batch_index: int = 0
batch: str = BATCHES[batch_index]

shot_count: int = 0

def check_button(img: image.Image, was_held: bool,
                 cx: int, cy: int, cr: int) -> tuple[bool, bool]:
    x, y, pressed = touch.read()

    # 屏幕坐标 → 图像坐标（必须和 screen.show 的 fit 模式一致）
    x, y = image.resize_map_pos_reverse(
        img.width(), img.height(), screen.width(), screen.height(),
        image.Fit.FIT_CONTAIN, x, y)

    inside = (x - cx) ** 2 + (y - cy) ** 2 <= cr ** 2
    held = bool(pressed) and inside
    just = held and not was_held
    return just, held

def draw_btn(img: image.Image, btn_state: bool):
    img.draw_circle(BTN_CX, BTN_CY, BTN_CR, 
        image.COLOR_WHITE if not btn_state else image.COLOR_BLACK)

def draw_switch_btn(img: image.Image, btn_state: bool):
    # 左下角圆按钮：按下变黑，圆内显示当前数据集序号
    img.draw_circle(SW_CX, SW_CY, SW_CR,
        image.COLOR_WHITE if not btn_state else image.COLOR_BLACK)
    img.draw_string(SW_CX - 8, SW_CY - 12, f"{batch_index + 1}",
        image.COLOR_BLACK if not btn_state else image.COLOR_WHITE)
    # 按钮右侧显示当前数据集名与序号
    img.draw_string(SW_CX + SW_CR + 8, SW_CY - 12,
        f"{batch} ({batch_index + 1}/{len(BATCHES)})")

def save_img(img: image.Image, dir: str):
    time_tick = time.ticks_ms()
    img.save(f"{dir}/shot-by-maix-{time_tick}.jpg")
    

if __name__ == "__main__":
    # main loop
    while True:
        # check and init system info
        full_path: str = f"{data_path_base}/{batch}"
        if not fs.exists(full_path):
            fs.mkdir(full_path)
        
        ms_begin = time.ticks_ms()

        img = cam.read()

        is_btn_just_pressed, is_btn_pressed = check_button(
            img, is_btn_pressed, BTN_CX, BTN_CY, BTN_CR)
        is_sw_just_pressed, is_sw_pressed = check_button(
            img, is_sw_pressed, SW_CX, SW_CY, SW_CR)

        if is_sw_just_pressed:
            # 循环切换数据集
            batch_index = (batch_index + 1) % len(BATCHES)
            batch = BATCHES[batch_index]
            print(f"Switch dataset -> {batch}")

        if is_btn_just_pressed:
            print("Btn pressed")
            shot_count += 1
            save_img(img, full_path)

        # draw ui element
        draw_btn(img, is_btn_pressed)
        draw_switch_btn(img, is_sw_pressed)
        if is_btn_pressed:
            img.draw_string(0, 30, f"btn_pressed: yes")
        else:
            img.draw_string(0, 30, f"btn_pressed: no")
        
        # fps
        ms_end = time.ticks_ms()
        img.draw_string(0, 0, f"Fps: {1000 / (ms_end - ms_begin)}")

        # show count
        shot_count = len(fs.listdir(full_path))
        img.draw_string(0, 60, f"Shot count: {shot_count}")
        img.draw_string(0, 90, f"Dataset: {batch}")
        screen.show(img)
