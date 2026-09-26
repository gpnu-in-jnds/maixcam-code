# Single file for maxicam pro
r"""工科大对象识别视觉：二维码任务解析 + YOLO 目标检测，结果经串口上报主机。

运行流程分两个阶段：

1. 二维码阶段：每帧扫描二维码，识别到后本地消费任务数据（二维码里的 3 位数字）。
   has_found_qrcode 置位之前不会执行任何 YOLO 检测。
2. 检测阶段：运行 YOLO，先按任务目标过滤掉非目标对象，再上报串口并在屏幕上绘制。

二维码数据语义（3 个字符数字）：
* 第 1 位：目标小球颜色，1=红 2=绿 3=蓝
* 第 2 位：靶子颜色，1=红 2=绿 3=蓝（暂不参与过滤，留给后续消费逻辑）
* 第 3 位：救援目标形状 Hostage_x，1=Hostage_1 2=Hostage_2 3=Hostage_3

串口协议：

* 检测帧（8 字节）struct.pack("<ihh", type, offset_x, offset_y)
          type 对应 YoloDetectedType（C 枚举默认 4 字节），
          offset_x / offset_y 为识别目标中心相对画面中心的像素偏移。
* 二维码通知帧（1 字节）0x80：识别成功后发送一次，仅用于通知上位机；
          二维码内容由本程序本地消费，不再随帧下发。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, unique
from typing import Final
import struct

from maix import app, camera, display, image, nn, pinmap, time, uart

# --------------------------------------------------------------------------- #
# 协议常量（串口帧格式，改动需与上位机同步）
# --------------------------------------------------------------------------- #
QRCODE_NOTIFY_CODE: Final[int] = 0x80                 # 二维码通知帧：首字节 0x80
DETECT_FRAME_STRUCT: Final[str] = "<ihh"              # DetectData: 枚举(4B) + int16 + int16
DETECT_FRAME_SIZE: Final[int] = struct.calcsize(DETECT_FRAME_STRUCT)
QRCODE_NOTIFY_FRAME: Final[bytes] = bytes((QRCODE_NOTIFY_CODE,))
QRCODE_NOTIFY_SIZE: Final[int] = len(QRCODE_NOTIFY_FRAME)
INT16_MIN: Final[int] = -0x8000
INT16_MAX: Final[int] = 0x7FFF

# --------------------------------------------------------------------------- #
# 硬件 / 模型常量
# --------------------------------------------------------------------------- #
UART_PORT: Final[str] = "/dev/ttyS0"
UART_TX_PIN: Final[str] = "A16"
UART_TX_PIN_FUNC: Final[str] = "UART0_TX"
UART_BAUDRATE: Final[int] = 115200
UART_ERROR_LOG_INTERVAL_MS: Final[int] = 1000         # 串口异常日志节流间隔

MODEL_PATH: Final[str] = "/root/cora/models/model-321293.maixcam/model_321293.mud"
MODEL_DUAL_BUFF: Final[bool] = True

# --------------------------------------------------------------------------- #
# 界面常量
# --------------------------------------------------------------------------- #
HUD_FPS_POS: Final[tuple[int, int]] = (0, 0)
HUD_QRCODE_POS: Final[tuple[int, int]] = (0, 30)
HUD_MISSION_POS: Final[tuple[int, int]] = (0, 60)
QRCODE_TEXT_OFFSET_Y: Final[int] = 16                 # 二维码文本相对角点的上移量
FPS_SMOOTHING: Final[float] = 0.2                     # 帧率平滑系数，0 表示不平滑
QRCODE_PREPROCESS_GRAYSCALE: Final[bool] = False      # 低分辨率场景可开启灰度预处理


@unique
class YoloDetectedType(IntEnum):
    """YOLO 标签对应的物品枚举，数值即串口协议值。"""

    RedBall   = 0
    BlueBall  = 1
    GreenBall = 2

    Hostage_1 = 3
    Hostage_2 = 4
    Hostage_3 = 5
    Barrel    = 6

    Unknown   = 7


LABEL_TO_TYPE: Final[dict[str, YoloDetectedType]] = {
    "red_ball":   YoloDetectedType.RedBall,
    "blue_ball":  YoloDetectedType.BlueBall,
    "green_ball": YoloDetectedType.GreenBall,
    "hostage_1":  YoloDetectedType.Hostage_1,
    "hostage_2":  YoloDetectedType.Hostage_2,
    "hostage_3":  YoloDetectedType.Hostage_3,
    "barrel":     YoloDetectedType.Barrel,
}


@unique
class QrcodeColor(IntEnum):
    """二维码里的颜色编码：1=红 2=绿 3=蓝。"""

    Red   = 1
    Green = 2
    Blue  = 3


# 二维码第 1、2 位数字 -> 颜色
COLOR_BY_DIGIT: Final[dict[str, QrcodeColor]] = {
    "1": QrcodeColor.Red,
    "2": QrcodeColor.Green,
    "3": QrcodeColor.Blue,
}

# 二维码第 3 位数字 -> 救援目标形状
HOSTAGE_BY_DIGIT: Final[dict[str, YoloDetectedType]] = {
    "1": YoloDetectedType.Hostage_1,
    "2": YoloDetectedType.Hostage_2,
    "3": YoloDetectedType.Hostage_3,
}

# 颜色 -> 对应的小球标签
COLOR_TO_BALL: Final[dict[QrcodeColor, YoloDetectedType]] = {
    QrcodeColor.Red:   YoloDetectedType.RedBall,
    QrcodeColor.Green: YoloDetectedType.GreenBall,
    QrcodeColor.Blue:  YoloDetectedType.BlueBall,
}

# 合法数字字符集，由颜色表推导，避免重复字面量
MISSION_DIGIT_CHARS: Final[frozenset[str]] = frozenset(COLOR_BY_DIGIT)

# 任务数据位数：3 位数字（目标小球颜色 / 靶子颜色 / Hostage_x）
MISSION_DIGIT_COUNT: Final[int] = 3


@dataclass(frozen=True)
class FrameCenter:
    """画面几何中心，检测帧偏移量的参考原点。"""

    x: int
    y: int


@dataclass(frozen=True)
class Detection:
    """一次 YOLO 检测结果（画面坐标系，原点在左上角）。"""

    obj_type: YoloDetectedType
    x: int
    y: int
    w: int
    h: int

    @property
    def center_x(self) -> int:
        return self.x + self.w // 2

    @property
    def center_y(self) -> int:
        return self.y + self.h // 2

    def offsets_to(self, center: FrameCenter) -> tuple[int, int]:
        """相对画面中心的偏移量，已裁剪到 int16 范围。"""
        return (
            clamp_int16(self.center_x - center.x),
            clamp_int16(self.center_y - center.y),
        )


@dataclass(frozen=True)
class QrcodeResult:
    """一次二维码识别结果。"""

    payload: str                              # 二维码原始文本，形如 "123" / "123\0"
    corners: tuple[tuple[int, int], ...] = () # 仅用于调试绘制，可能为空


@dataclass(frozen=True)
class MissionTarget:
    """本地消费出的任务目标。

    第 1 位目标小球颜色、第 2 位靶子颜色（暂不参与过滤）、第 3 位救援目标形状。
    """

    ball_color: QrcodeColor               # 目标小球颜色
    board_color: QrcodeColor              # 靶子颜色，留给后续消费逻辑
    hostage_type: YoloDetectedType        # 救援目标形状 Hostage_x
    raw: str                              # 原始 3 位数字，便于日志与调试

    @property
    def ball_type(self) -> YoloDetectedType:
        """目标小球颜色对应的检测标签。"""
        return COLOR_TO_BALL[self.ball_color]

    def is_target(self, obj_type: YoloDetectedType) -> bool:
        """目标小球与目标 Hostage_x 之外的对象都不属于本次任务。"""
        return obj_type in (self.ball_type, self.hostage_type)

    def describe(self) -> str:
        return (f"ball={self.ball_color.name} board={self.board_color.name} "
                f"target={self.hostage_type.name}")


def clamp_int16(value: int) -> int:
    """把数值裁剪到 int16 范围，避免 struct.pack 越界抛错打断主循环。"""
    return max(INT16_MIN, min(INT16_MAX, int(value)))


def label_to_type(label: str) -> YoloDetectedType:
    """YOLO 标签文本 -> 物品枚举，未知标签归为 Unknown。"""
    return LABEL_TO_TYPE.get(label, YoloDetectedType.Unknown)


def parse_mission(payload: str) -> MissionTarget | None:
    """把二维码文本解析为本地任务目标。

    环境约定 payload 形如 "123"（可能带结尾 '\0'）：先按第一个 '\0' 截断并去掉空白，
    再要求恰好 MISSION_DIGIT_COUNT 位数字且每位都属于 MISSION_DIGIT_CHARS；
    非法内容返回 None，表示该码无效（不进入检测阶段、不发送通知）。
    """
    digits = payload.split("\0", 1)[0].strip()
    if len(digits) != MISSION_DIGIT_COUNT:
        return None
    if any(char not in MISSION_DIGIT_CHARS for char in digits):
        return None

    ball_digit, board_digit, hostage_digit = digits
    return MissionTarget(
        ball_color=COLOR_BY_DIGIT[ball_digit],
        board_color=COLOR_BY_DIGIT[board_digit],
        hostage_type=HOSTAGE_BY_DIGIT[hostage_digit],
        raw=digits,
    )


def pack_detect_frame(detect_type: YoloDetectedType, offset_x: int, offset_y: int) -> bytes:
    """打包检测帧：DetectData。"""
    return struct.pack(
        DETECT_FRAME_STRUCT, int(detect_type), clamp_int16(offset_x), clamp_int16(offset_y)
    )


def qrcode_notify_frame() -> bytes:
    """二维码通知帧：单字节 0x80，仅通知上位机「二维码已识别」。"""
    return QRCODE_NOTIFY_FRAME


def build_detections(objs: list, labels: list[str]) -> list[Detection]:
    """把 YOLO 输出对象转换为 Detection 列表。"""
    return [
        Detection(
            obj_type=label_to_type(labels[obj.class_id]),
            x=int(obj.x),
            y=int(obj.y),
            w=int(obj.w),
            h=int(obj.h),
        )
        for obj in objs
    ]


def filter_detections(detections: list[Detection],
                      mission: MissionTarget) -> list[Detection]:
    """丢弃非目标对象：只保留目标小球与目标 Hostage_x。"""
    return [det for det in detections if mission.is_target(det.obj_type)]


def qrcode_corners(qr) -> tuple[tuple[int, int], ...]:
    """读取二维码四角坐标，接口不可用时退化为空元组。"""
    try:
        return tuple((int(px), int(py)) for px, py in qr.corners())
    except Exception:
        return ()


class QrcodeScanner:
    """二维码扫描器。视觉环境约定画面中有且仅有一个二维码。"""

    def __init__(self, preprocess_gray: bool = QRCODE_PREPROCESS_GRAYSCALE) -> None:
        self._preprocess_gray = preprocess_gray
        self._decode_error_logged = False

    def scan(self, img: image.Image) -> QrcodeResult | None:
        """识别二维码，返回识别结果；未识别到时返回 None。"""
        try:
            if self._preprocess_gray:
                img = img.to_format(image.Format.FMT_GRAYSCALE)
            qrcodes = img.find_qrcodes()
        except Exception as exc:
            if not self._decode_error_logged:
                self._decode_error_logged = True
                print(f"[warn] qrcode scan failed, skip this frame: {exc}")
            return None

        if len(qrcodes) == 0:
            return None
        if len(qrcodes) > 1:
            print(f"[warn] found {len(qrcodes)} qrcodes, use the first one")

        qr = qrcodes[0]
        return QrcodeResult(payload=qr.payload(), corners=qrcode_corners(qr))


class FrameSender:
    """串口帧发送器：串口异常只告警，不打断主循环。"""

    def __init__(self, port: str = UART_PORT, baudrate: int = UART_BAUDRATE) -> None:
        self._port = port
        self._baudrate = baudrate
        self._dev: uart.UART | None = None
        self._last_error_ms: int | None = None
        self._open()

    def _open(self) -> None:
        pinmap.set_pin_function(UART_TX_PIN, UART_TX_PIN_FUNC)
        self._dev = uart.UART(
            self._port,
            self._baudrate,
            uart.BITS.BITS_8,
            uart.PARITY.PARITY_NONE,
            uart.STOP.STOP_1,
        )

    def send(self, payload: bytes) -> bool:
        """发送一帧，返回是否成功。"""
        if self._dev is None:
            self._reopen()
            if self._dev is None:
                return False
        try:
            self._dev.write(payload)
            return True
        except Exception as exc:
            self._dev = None
            self._log_error(f"uart write failed: {exc}")
            return False

    def close(self) -> None:
        self._dev = None

    def _reopen(self) -> None:
        try:
            self._open()
        except Exception as exc:
            self._log_error(f"uart reopen failed: {exc}")

    def _log_error(self, message: str) -> None:
        now_ms = time.ticks_ms()
        if (
            self._last_error_ms is None
            or now_ms - self._last_error_ms >= UART_ERROR_LOG_INTERVAL_MS
        ):
            self._last_error_ms = now_ms
            print(f"[warn] {message}")


class FpsMeter:
    """帧率统计，带平滑，并避免同一毫秒内两帧导致除零。"""

    def __init__(self, smoothing: float = FPS_SMOOTHING) -> None:
        self._smoothing = smoothing
        self._fps: float = 0.0

    def tick(self, elapsed_ms: int) -> float:
        instant_fps = 1000.0 / max(1, int(elapsed_ms))
        if self._fps <= 0.0:
            self._fps = instant_fps
        else:
            self._fps = self._fps * (1.0 - self._smoothing) + instant_fps * self._smoothing
        return self._fps


def draw_detection(img: image.Image, det: Detection) -> None:
    """绘制检测框与标签。"""
    img.draw_rect(det.x, det.y, det.w, det.h, image.COLOR_RED)
    img.draw_string(det.x, det.y, det.obj_type.name, image.COLOR_RED)


def draw_qrcode(img: image.Image, qr: QrcodeResult) -> None:
    """绘制二维码角点框与内容。"""
    if not qr.corners:
        img.draw_string(*HUD_QRCODE_POS, f"QR: {qr.payload}", image.COLOR_GREEN)
        return

    corner_count = len(qr.corners)
    for index, (px, py) in enumerate(qr.corners):
        nx, ny = qr.corners[(index + 1) % corner_count]
        img.draw_line(px, py, nx, ny, image.COLOR_GREEN)

    first_x, first_y = qr.corners[0]
    img.draw_string(first_x, first_y - QRCODE_TEXT_OFFSET_Y, f"QR: {qr.payload}",
                    image.COLOR_GREEN)


def draw_hud(img: image.Image, fps: float, mission: MissionTarget | None,
             qrcode_reported: bool) -> None:
    """绘制帧率、二维码状态与本地任务目标。"""
    img.draw_string(*HUD_FPS_POS, f"Fps: {fps:.1f}")

    if mission is None:
        img.draw_string(*HUD_QRCODE_POS, "QRCode: waiting")
        return

    status = "reported" if qrcode_reported else "reporting"
    img.draw_string(*HUD_QRCODE_POS, f"QRCode: {status}")
    img.draw_string(*HUD_MISSION_POS, mission.describe())


def report_detections(sender: FrameSender, detections: list[Detection],
                      center: FrameCenter) -> None:
    """上报全部检测帧。"""
    for det in detections:
        offset_x, offset_y = det.offsets_to(center)
        sender.send(pack_detect_frame(det.obj_type, offset_x, offset_y))


def report_qrcode(sender: FrameSender) -> bool:
    """发送二维码通知帧（单字节 0x80），发送成功才允许锁存。"""
    if sender.send(qrcode_notify_frame()):
        print("qrcode notified: 0x80")
        return True
    print("[warn] qrcode notify frame not sent, retry next frame")
    return False


def main() -> None:
    sender = FrameSender()

    yolo = nn.YOLOv5(MODEL_PATH, MODEL_DUAL_BUFF)
    cam = camera.Camera(yolo.input_width(), yolo.input_height())
    screen = display.Display()

    center = FrameCenter(yolo.input_width() // 2, yolo.input_height() // 2)
    scanner = QrcodeScanner()
    fps_meter = FpsMeter()

    print(
        f"frame layout: detect {DETECT_FRAME_SIZE}B, "
        f"qrcode notify {QRCODE_NOTIFY_SIZE}B (0x{QRCODE_NOTIFY_CODE:02X}), "
        f"image {yolo.input_width()}x{yolo.input_height()}, center ({center.x}, {center.y})"
    )

    has_found_qrcode: bool = False          # 二维码是否已识别并本地消费成功
    qrcode_reported: bool = False           # 二维码帧是否已成功上报主机
    mission: MissionTarget | None = None    # 本地任务目标

    try:
        while not app.need_exit():
            ms_begin = time.ticks_ms()
            img = cam.read()

            # ---- 阶段一：二维码。上报成功前持续扫描；has_found_qrcode 之前不跑 YOLO ----
            if not qrcode_reported:
                qrcode = scanner.scan(img)
                if qrcode is not None:
                    draw_qrcode(img, qrcode)

                    if mission is None:
                        mission = parse_mission(qrcode.payload)
                        if mission is not None:
                            has_found_qrcode = True
                            print(f"mission parsed: {mission.describe()}")
                            # TODO: 任务消费逻辑（例如靶子颜色 board_color）接在这里
                        else:
                            print(f"[warn] invalid qrcode payload: {qrcode.payload!r}")

                    if mission is not None:         # 解析出合法任务后才通知上位机
                        qrcode_reported = report_qrcode(sender)

            # ---- 阶段二：YOLO。仅识别到二维码后执行，且先过滤掉非目标对象 ----
            if has_found_qrcode and mission is not None:
                detections = filter_detections(
                    build_detections(yolo.detect(img), yolo.labels), mission)
                report_detections(sender, detections, center)
                for det in detections:
                    draw_detection(img, det)

            draw_hud(img, fps_meter.tick(time.ticks_ms() - ms_begin), mission,
                     qrcode_reported)
            screen.show(img)
    finally:
        sender.close()


if __name__ == "__main__":
    main()
