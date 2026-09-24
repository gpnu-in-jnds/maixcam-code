/**
 * @file detect_data.h
 * @brief 来自Maixcam串口识别信息的数据约定
 * @author Cora:_)
 * @Copyright (c) 2026 Aiot. All Rights Reserved.
 */

#ifndef __DETECT_DATA_H__
#define __DETECT_DATA_H__

#include <stdint.h>
#include <stdbool.h>

/**
 * @brief maxicam识别到二维码后的通知包
 * @note maxicam识别后仅发送单字节数据包，即0x80
 */ 
#define QRCODE_NOTIFY_PACK 0x80

typedef enum __DetectType {
    DETECT_REDBALL   = 0,
    DETECT_BLUEBALL  = 1,
    DETECT_GREANBALL = 2,

    DETECT_HOSTAGE_1 = 3,
    DETECT_HOSTAGE_2 = 4,
    DETECT_HOSTAGE_3 = 5,
    DETECT_BARREL    = 6,

    DETECT_UNKNOWN   = 7,
} DetectType;

/**
 * @brief 物体识别数据包
 * @note 单字节对齐
 */
#pragma pack(1)
typedef struct __DetectData {
    uint8_t type;
    int16_t offset_x;
    int16_t offset_y;
} DetectData;

#endif

