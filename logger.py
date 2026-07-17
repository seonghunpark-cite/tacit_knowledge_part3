import csv
import os
import time
from datetime import datetime

import serial
from serial import SerialException


# Arduino가 연결된 포트로 수정
SERIAL_PORT = "COM3"

BAUD_RATE = 115200

# 저장할 CSV 파일 이름
CSV_FILE = "hx711_log.csv"


def open_serial():
    """Arduino 시리얼 포트를 엽니다."""
    try:
        ser = serial.Serial(
            port=SERIAL_PORT,
            baudrate=BAUD_RATE,
            timeout=2
        )

        # Arduino가 시리얼 연결 시 재시작될 시간을 기다림
        time.sleep(3)

        # 연결 직후 남아 있는 불완전한 데이터 제거
        ser.reset_input_buffer()

        return ser

    except SerialException as error:
        print(f"시리얼 포트를 열 수 없습니다: {error}")
        raise


def main():
    ser = open_serial()

    file_exists = os.path.exists(CSV_FILE)
    file_is_empty = not file_exists or os.path.getsize(CSV_FILE) == 0

    print(f"Arduino 연결 완료: {SERIAL_PORT}")
    print(f"CSV 저장 위치: {os.path.abspath(CSV_FILE)}")
    print("종료하려면 Ctrl+C를 누르세요.")

    try:
        with open(
            CSV_FILE,
            mode="a",
            newline="",
            encoding="utf-8-sig"
        ) as csv_file:

            writer = csv.writer(csv_file)

            if file_is_empty:
                writer.writerow([
                    "PC_Time",
                    "Time_ms",
                    "Vcc_mV",
                    "Raw1",
                    "Raw2",
                    "Baseline1",
                    "Baseline2",
                    "Weight1_g",
                    "Weight2_g",
                    "Total_g",
                    "LoadActive",
                    "Stable",
                    "BaselineTracking",
                    "ZeroReady",
                    "MeasurementArmed",
                    "MeasurementValid",
                ])

                csv_file.flush()

            while True:
                raw_line = ser.readline()

                if not raw_line:
                    continue

                try:
                    line = raw_line.decode(
                        "utf-8",
                        errors="ignore"
                    ).strip()

                except UnicodeDecodeError:
                    continue

                if not line:
                    continue

                # Arduino에서 보낸 헤더는 저장하지 않음
                if line.startswith("Time_ms"):
                    continue

                values = line.split(",")

                # 정상 데이터는 총 15개 열
                if len(values) != 15:
                    print(f"잘못된 데이터 무시: {line}")
                    continue

                pc_time = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S.%f"
                )[:-3]

                writer.writerow([pc_time] + values)

                # 매 측정값마다 실제 파일에 즉시 반영
                csv_file.flush()

                print(
                    f"\r저장 중 | "
                    f"PC 시간: {pc_time} | "
                    f"Total: {values[-7]} g",
                    end="",
                    flush=True
                )

    except KeyboardInterrupt:
        print("\n기록을 종료합니다.")

    finally:
        ser.close()
        print("시리얼 포트를 닫았습니다.")


if __name__ == "__main__":
    main()