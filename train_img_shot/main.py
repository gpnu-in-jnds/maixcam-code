from maix import camera, display, err, fs, image, time, touchscreen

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

# train image save path
DATA_PATH_BASE: str = "/root/train_data"

# circle button conf (右侧: 拍照)
BTN_CR: int = 60
BTN_CX: int = screen.width() - BTN_CR
BTN_CY: int = int(screen.height() / 2)

# switch button conf (左下角: 切换数据集)
SW_CR: int = 40
SW_MARGIN: int = 10
SW_CX: int = SW_CR + SW_MARGIN
SW_CY: int = screen.height() - SW_CR - SW_MARGIN

# clear button conf (右下角: 清空全部数据集)
CLR_CR: int = 40
CLR_MARGIN: int = 10

# confirm dialog conf
DIALOG_NONE: int = 0
DIALOG_CLEAR: int = 1
DLG_PANEL_H: int = 200
DLG_PANEL_MAX_W: int = 420
DLG_BTN_H: int = 56
DLG_GAP: int = 20
TOAST_MS: int = 1500

# button state
is_btn_pressed: bool = False
is_sw_pressed: bool = False
is_clr_pressed: bool = False

# confirm dialog state
dialog_state: int = DIALOG_NONE
dlg_confirm_held: bool = False
dlg_cancel_held: bool = False
dlg_total: int = 0

# toast state
toast_text: str = ""
toast_until: int = 0

batch_index: int = 0
batch: str = BATCHES[batch_index]

shot_count: int = 0


def map_touch(img: image.Image) -> tuple[int, int, bool]:
    """屏幕触摸坐标 -> 图像坐标（必须和 screen.show 的 fit 模式一致）"""
    x, y, pressed = touch.read()
    x, y = image.resize_map_pos_reverse(
        img.width(), img.height(), screen.width(), screen.height(),
        image.Fit.FIT_CONTAIN, x, y)
    return x, y, bool(pressed)


def hit_circle(x: int, y: int, pressed: bool, was_held: bool,
               cx: int, cy: int, cr: int) -> tuple[bool, bool]:
    """返回 (本次刚按下, 当前是否按住)"""
    held = pressed and (x - cx) ** 2 + (y - cy) ** 2 <= cr ** 2
    return (held and not was_held), held


def hit_rect(x: int, y: int, pressed: bool, was_held: bool,
             rx: int, ry: int, rw: int, rh: int) -> tuple[bool, bool]:
    """返回 (本次刚按下, 当前是否按住)"""
    held = pressed and rx <= x <= rx + rw and ry <= y <= ry + rh
    return (held and not was_held), held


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


def draw_clear_btn(img: image.Image, cx: int, cy: int, btn_state: bool):
    # 右下角圆按钮：白底黑字，按下变黑底白字，外圈红色提示这是危险操作
    img.draw_circle(cx, cy, CLR_CR,
        image.COLOR_WHITE if not btn_state else image.COLOR_BLACK, thickness=-1)
    img.draw_circle(cx, cy, CLR_CR, image.COLOR_RED, thickness=2)
    img.draw_string(cx - 14, cy - 8, "CLR",
        image.COLOR_BLACK if not btn_state else image.COLOR_WHITE)


def draw_text_center(img: image.Image, y: int, text: str, color, scale: float = 1.0):
    w = image.string_size(text, scale).width()
    img.draw_string((img.width() - w) // 2, y, text, color, scale=scale)


def draw_dialog_button(img: image.Image, rect: tuple[int, int, int, int],
                       text: str, color, text_color, pressed: bool):
    x, y, w, h = rect
    img.draw_rect(x, y, w, h, color, thickness=-1)
    img.draw_rect(x, y, w, h, image.COLOR_BLACK if pressed else text_color,
        thickness=4 if pressed else 2)
    tw = image.string_size(text, 1.2).width()
    th = image.string_size(text, 1.2).height()
    img.draw_string(x + (w - tw) // 2, y + (h - th) // 2, text, text_color, scale=1.2)


def dialog_rects(img: image.Image):
    """返回 (面板, 取消按钮, 确认按钮) 的矩形 (x, y, w, h)"""
    panel_w = min(img.width() - 40, DLG_PANEL_MAX_W)
    panel_h = DLG_PANEL_H
    px = (img.width() - panel_w) // 2
    py = (img.height() - panel_h) // 2

    btn_w = (panel_w - DLG_GAP * 3) // 2
    btn_y = py + panel_h - DLG_BTN_H - DLG_GAP

    panel = (px, py, panel_w, panel_h)
    cancel_rect = (px + DLG_GAP, btn_y, btn_w, DLG_BTN_H)
    confirm_rect = (px + DLG_GAP * 2 + btn_w, btn_y, btn_w, DLG_BTN_H)
    return panel, cancel_rect, confirm_rect


def draw_clear_dialog(img: image.Image, total: int,
                      cancel_pressed: bool, confirm_pressed: bool):
    panel, cancel_rect, confirm_rect = dialog_rects(img)
    px, py, panel_w, panel_h = panel

    # 背板 + 边框
    img.draw_rect(px, py, panel_w, panel_h, image.COLOR_BLACK, thickness=-1)
    img.draw_rect(px, py, panel_w, panel_h, image.COLOR_WHITE, thickness=2)

    # 文案（默认字体只有 ASCII，这里保持英文，避免出现方块）
    draw_text_center(img, py + 30, "CLEAR ALL DATA?", image.COLOR_WHITE, scale=1.2)
    draw_text_center(img, py + 66, f"{total} images, can NOT be undone",
        image.COLOR_GRAY, scale=0.9)

    # 按钮
    draw_dialog_button(img, cancel_rect, "Cancel",
        image.COLOR_WHITE, image.COLOR_BLACK, cancel_pressed)
    draw_dialog_button(img, confirm_rect, "Confirm",
        image.COLOR_RED, image.COLOR_WHITE, confirm_pressed)


def batch_dir() -> str:
    """当前批次目录，不存在则创建"""
    path = f"{DATA_PATH_BASE}/{batch}"
    if not fs.exists(path):
        fs.mkdir(path)
    return path


def list_dir_count(path: str) -> int:
    if not fs.exists(path):
        return 0
    try:
        return len(fs.listdir(path))
    except Exception as e:
        print(f"listdir failed: {path}: {e}")
        return 0


def count_dataset_images() -> int:
    """统计 train_data 下各批次的图片数，用于确认框提示"""
    if not fs.exists(DATA_PATH_BASE):
        return 0
    total = 0
    for name in fs.listdir(DATA_PATH_BASE):
        path = f"{DATA_PATH_BASE}/{name}"
        try:
            total += len([f for f in fs.listdir(path)
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        except Exception as e:
            print(f"count failed: {path}: {e}")
    return total


def clear_all_datasets() -> tuple[int, int]:
    """删除 train_data 下所有条目（保留根目录），返回 (成功条目数, 失败条目数)"""
    if not fs.exists(DATA_PATH_BASE):
        return 0, 0

    removed: int = 0
    failed: int = 0
    for name in fs.listdir(DATA_PATH_BASE):
        path = f"{DATA_PATH_BASE}/{name}"
        e = fs.rmdir(path, recursive=True)
        if e == err.Err.ERR_NONE:
            removed += 1
            continue
        e2 = fs.remove(path)  # 不是目录，按普通文件删
        if e2 == err.Err.ERR_NONE:
            removed += 1
        else:
            failed += 1
            print(f"clear failed: {path} rmdir={e} remove={e2}")

    print(f"clear done: removed={removed} failed={failed}")
    return removed, failed


def save_img(img: image.Image, dir: str):
    time_tick = time.ticks_ms()
    img.save(f"{dir}/shot-by-maix-{time_tick}.jpg")


if __name__ == "__main__":
    # main loop
    while True:
        ms_begin = time.ticks_ms()

        img = cam.read()

        # 右下角清空按钮位置（按图像尺寸计算，随分辨率自适应）
        clr_cx = img.width() - CLR_CR - CLR_MARGIN
        clr_cy = img.height() - CLR_CR - CLR_MARGIN

        # 每帧只采样一次触摸
        tx, ty, pressed = map_touch(img)

        if dialog_state == DIALOG_CLEAR:
            # 模态：确认框打开期间只处理自己的按钮，忽略拍照/切换，避免误操作
            _, cancel_rect, confirm_rect = dialog_rects(img)
            is_cancel_just, dlg_cancel_held = hit_rect(
                tx, ty, pressed, dlg_cancel_held, *cancel_rect)
            is_confirm_just, dlg_confirm_held = hit_rect(
                tx, ty, pressed, dlg_confirm_held, *confirm_rect)

            if is_cancel_just:
                print("Clear cancelled")
                dialog_state = DIALOG_NONE
            elif is_confirm_just:
                removed, failed = clear_all_datasets()
                dialog_state = DIALOG_NONE
                if failed > 0:
                    toast_text = f"Clear failed: ok={removed} failed={failed}"
                elif removed > 0:
                    toast_text = f"Cleared {removed} dirs / {dlg_total} images"
                else:
                    toast_text = "Nothing to clear"
                toast_until = time.ticks_ms() + TOAST_MS
                print(f"Clear result: {toast_text}")
        else:
            is_btn_just_pressed, is_btn_pressed = hit_circle(
                tx, ty, pressed, is_btn_pressed, BTN_CX, BTN_CY, BTN_CR)
            is_sw_just_pressed, is_sw_pressed = hit_circle(
                tx, ty, pressed, is_sw_pressed, SW_CX, SW_CY, SW_CR)
            is_clr_just_pressed, is_clr_pressed = hit_circle(
                tx, ty, pressed, is_clr_pressed, clr_cx, clr_cy, CLR_CR)

            if is_sw_just_pressed:
                # 循环切换数据集
                batch_index = (batch_index + 1) % len(BATCHES)
                batch = BATCHES[batch_index]
                print(f"Switch dataset -> {batch}")

            # 切换后立刻同步目录，保证同一帧拍照/计数用的是新批次
            full_path = batch_dir()

            if is_btn_just_pressed:
                print("Btn pressed")
                save_img(img, full_path)

            if is_clr_just_pressed:
                # 打开二次确认框；重置弹窗按钮状态，避免手指还按着就误命中
                dlg_confirm_held = False
                dlg_cancel_held = False
                dlg_total = count_dataset_images()
                dialog_state = DIALOG_CLEAR
                print(f"Ask clear confirm, total images: {dlg_total}")

        # 清空数据集后当前批次目录可能不存在，这里补建并重新计数
        full_path = batch_dir()
        shot_count = list_dir_count(full_path)

        # draw ui element
        draw_btn(img, is_btn_pressed)
        draw_switch_btn(img, is_sw_pressed)
        draw_clear_btn(img, clr_cx, clr_cy, is_clr_pressed)
        if is_btn_pressed:
            img.draw_string(0, 30, f"btn_pressed: yes")
        else:
            img.draw_string(0, 30, f"btn_pressed: no")

        # fps
        ms_end = time.ticks_ms()
        img.draw_string(0, 0, f"Fps: {1000 / (ms_end - ms_begin)}")

        # show count
        img.draw_string(0, 60, f"Shot count: {shot_count}")
        img.draw_string(0, 90, f"Dataset: {batch}")

        # toast
        if toast_text and time.ticks_ms() < toast_until:
            draw_text_center(img, 20, toast_text, image.COLOR_YELLOW, scale=1.0)

        # 确认框画在最上层
        if dialog_state == DIALOG_CLEAR:
            draw_clear_dialog(img, dlg_total, dlg_cancel_held, dlg_confirm_held)

        screen.show(img)
