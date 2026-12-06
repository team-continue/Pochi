# main1 bring-up

STM32G474CBT6の周期SPI・RobStride 02・Power Board・IMUの立ち上げ用ファームウェア。
CubeMX生成コードは `USER CODE` から `setup()` / `loop()` を呼び、
手書きのファームウェアは `User/` に置く。通常ビルドはトルク投入禁止。

## コード構成

| 場所 | 役割 |
| --- | --- |
| `User/main.cpp` / `User/irq.cpp` | CubeMXとの接点。初期化・ループの順序、DMA/EXTIの振り分け |
| `User/app/cyclic_link.*` | Orin指令をモーターとLEDへ振り分け、次回転送用の状態を組み立てる |
| `User/app/motor_bus.*` / `power_monitor.*` | CANポーリングと状態管理。トルク許可・停止監視は `MotorBus` が担当し、SPIフレームは扱わない |
| `User/app/joint_layout.hpp` | 論理スロット対CANバス・ID、関節ゼロ点・可動域 |
| `User/app/status_led.hpp` | 基板LEDの起動・待機・通信中パターン |
| `User/lib/stm32/` | SPI1スレーブDMA、FDCAN送受信、LED PWM。指令や状態の意味は解釈しない |
| `User/lib/imu/` | ICM45686の取得とMadgwick姿勢推定。公式ドライバ本体は `third_party/icm45686/` |
| `User/lib/protocol/` | 周期SPI v4、RobStride 02、Power Boardのバイト変換。HALに依存しない |

CANの実装は現行のRobStride 02とPower Boardのみを置く。旧CANループバックや互換経路は残さない。
`diagnostics/legacy/` にあるのは旧SPIの診断コードとスクリプトで、通常ファームウェアには
リンクしない。現行のOrin用確認スクリプトは `tools/orin_cyclic.py`。

## 基板ステータスLED

D1（PB2、High点灯）は初期化中は消灯、初期化が終わったら点灯する。
Orinから直近50 ms以内に有効なSPI指令を受け、CAN1/2の全12台の位置応答が100 ms未満の
ときは50 msごとに反転する（1周期100 ms）。Orinの指令途絶、モーター1台以上の未応答または
CAN1/2のbus-offで点灯へ戻る。トルクOFF時のType 17位置読出しも応答として扱う。
Power Boardの応答とLEDテープPWMは、この表示条件には含まない。

## ローカルビルド

リポジトリルートでドライバを取得してから、`main1` でビルドする。

```sh
git submodule update --init -- pochi_hardware/stm/main1/third_party/icm45686
cd pochi_hardware/stm/main1
cmake -S . -B build/bringup-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=cmake/gcc-arm-none-eabi.cmake \
  -DMAIN1_ALLOW_MIT=OFF
cmake --build build/bringup-release
```

## 書き込み

`cmake --build build/bringup-release --target flash` で書き込む。STM32CubeProgrammer CLI
（`STM32_Programmer_CLI`）が必要。macOSはST-Link/SWD、Linux（Orin）はUART ROMブートローダーを使う。
モーターのトルクはOFFにしておく（書き込み中はSTMが2回リセットされる）。

Orinでは `tools/flash_orin.sh` が次の順に処理する。失敗やCtrl+Cでも必ず4へ進む。

1. 40ピン29番（BOOT0、`gpiochip0` line 105 = PQ.05）をHighに保持
2. 40ピン12番（`gpiochip0` line 50 = PH.07）を20 ms High → Q1がNRSTを引き、ROMブートローダーで起動
3. `/dev/ttyTHS1`（40ピン8/10番 = USART2 PA3/PA2）、115200 baudで書き込み・ベリファイ
4. BOOT0を解放（R8でLow）してもう一度リセットし、アプリケーションを起動

Orinの40ピンは初期状態でSPI1・29番・12番の出力が無効（tristate）なので、
`tools/orin/pochi-main1-hdr40.dts` のオーバーレイを一度入れて再起動する。
`tools/orin/setup_orin.sh` がオーバーレイの登録、`dialout`/`gpio` グループ、`python3-spidev`、
STM32CubeProgrammer CLI（st.comから落とした「Linux Arm」の.debを `--cubeprog-deb` で渡す）をまとめて行い、
再起動後に `tools/orin/setup_orin.sh --check` で確認できる。何度実行してもよい。
jetson-io標準のspi1設定はtristate=1でSCK/MOSI/CSが出ないため使わない。

ポート・GPIOはCMakeキャッシュ変数 `STM32_UART_PORT` / `STM32_UART_BAUD` / `STM32_GPIO_CHIP` /
`STM32_BOOT0_LINE` / `STM32_NRST_LINE` で変えられる。実行ユーザーには `dialout` と `gpio` グループが要る。
Option bytesは工場出荷値（`nSWBOOT0=1`、RDP Level 0）を前提にしている。
ROMブートローダーはSPI1（PA4–PA7）も待ち受けるので、書き込み中はOrinの周期SPIを止める。

`main1.elf`、`main1.hex`、`main1.bin` が生成される。ビルドのみでは実機に書き込まない。

## Orin ↔ STM：SPI1の周期交換

Orinマスターの `spidev` で20 MHzを指定する。STMはMode 0、8 bit、MSB firstの
スレーブ。CSを連続してLowにしたまま**192バイトの全二重転送を10 msごとに1回**行う。
20 MHzならクロックだけで76.8 µs（CSの余白やOSの遅延を除く）。
初回は起動後150 ms以上待ち、転送間はCS Highのまま5 ms以上あける。
実効SCK、DMA・CRCエラーは実機確認が必要。

MOSIは毎回MIT目標、MISOは毎回STMが転送前に用意した状態。STMは同じ転送内でCANの応答を
待たない。指令の受理確認には状態の `accepted_command` を使う（トルクON確認とは別）。
状態・IMUの時刻はSTMのTIM5（µs、32 bit）。CANデータには状態時刻からの相対年齢を付ける。
Orinとの時刻同期はしていない。

Orinの `python3-spidev` を使う確認スクリプトは、必ずenableマスク0で送る。
実機初回は `--speed-hz 4000000` で試してから8 MHz、20 MHzへ上げる。
旧1024バイト周期SPI（v3）や、旧16/32バイトの診断PING・`READ_ATTITUDE` とは互換性がない。

```sh
python3 tools/orin_cyclic.py --device /dev/spidev0.0 --count 500
```

| バイト | Orin → STM | STM → Orin |
| --- | --- | --- |
| 0–3 | `PC`、v4、フラグ（bit 0=停止） | `PC`、v4、状態フラグ（bit 7=STM → Orin） |
| 4–7 | 指令連番、enableマスク（12軸） | 状態連番、受理済み指令連番 |
| 8–15 | 予約、0 | TIM5時刻、12軸RUN確認とCAN1–3のヘルス、診断セレクタと年齢 |
| 16–135 | 10バイト×12軸のMIT目標 | 10バイト×12軸のCAN状態 |
| 136–155 | 136–137：LEDテープ1・2（uint8×2）、138–155：0 | IMU時刻（uint32）とクォータニオン `w,x,y,z`（float32×4） |
| 156–163 | 0 | ローテーション診断1件（8バイト） |
| 164–187 | 0 | Power Boardの状態（24バイト） |
| 188–191 | バイト0〜187のCRC32/IEEE | 同左 |

SPIの多バイトフィールドはLE（CANの生データには手を加えない）。連番はuint16で周回する。
MIT目標は `q [rad], dq [rad/s], Kp, Kd, tau_ff [Nm]` の順に16 bit×5。
符号付きの `q,dq,tau_ff` は ±32767 をそれぞれ可動範囲（1軸目±π、2・3軸目±3π/4）、
±44 rad/s、±17 Nmへ線形対応させる。符号なしの `Kp,Kd` は0〜65535を0〜500、0〜5へ対応させる。
状態フラグのbit 0〜4は「受理済み指令あり／指令有効／MIT有効ビルド／再許可前にenable=0が必要／
IMU有効」。状態バイト12–13のbit 0〜11はRUN、bit 12〜14はCAN1〜3のヘルス。

LEDは `0` 消灯、`255` 全点灯、間は1 kHz PWMのデューティ比を線形に指定する。
TIM2 CH1/PA15 → J8のPWM、TIM2 CH2/PA1 → J9のPWM。PWM入力のあるテープ／ドライバ向けで、
電源端子そのものはPWMしていない。起動時は0、停止指令または50 msのSPI指令途絶でも0になる。
`--led1 64 --led2 128` のように指定でき、トルク許可とは独立して動く。
ファームウェア起動前やSTM側が無給電のときは、絶縁ICのデフォルト出力がHighであり、
ソフトウェアでの消灯とは別扱い。

状態レコードの詳細は [cyclic_protocol.hpp](User/lib/protocol/cyclic_protocol.hpp) と
[Pythonのデコーダ](tools/orin_cyclic.py) を参照。各軸はType 2の生8バイト（位置・速度・トルク・
温度）、モード2 bit＋簡易故障6 bit、年齢／種類の1バイト。最後のバイトのbit 0〜5は2 ms単位の
年齢（63は無効）、bit 6は機械位置のみ（先頭4バイトがType 17由来のfloat32）、bit 7は詳細故障あり。
Type 2の数値はSPI転送時に再量子化しない。Type 17の機械位置を使う場合、速度・トルク・温度は送らない。

診断セレクタ（バイト14）は上位4 bitが種類、下位4 bitが論理スロット。バイト15は10 ms単位の年齢。
種類1はType 21の故障・警告（uint32×2を含む生8バイト）、2/3はType 17の通常／エラー応答、
4はCRC/指令拒否、SPI異常、モーターCAN・Power Board CANのRX FIFO損失（uint16×4）。
更新された故障を優先し、それ以外はローテーションで送る。全CANフレームをログとして転送する仕様ではない。

## CANとMITの立ち上げ

3バスともClassic CAN、29 bit拡張ID、1 Mbps。

| バス | 接続先 | SPIの論理スロット |
| --- | --- | --- |
| CAN1 | RobStride 02：物理ID 1〜6 | 0〜5 |
| CAN2 | RobStride 02：物理ID 7〜12 | 6〜11 |
| CAN3 | RobStride Power Board：既定ID `0xAA` | モーター枠とは別（24バイト） |

モーターのIDを書き換える機能はない。初回は実配線、モーターIDと物理位置の対応、ゼロ点を確認する。
STM側の [joint_layout.hpp](User/app/joint_layout.hpp) とPython側の `ZERO_RAD` は
同じ論理スロット順を使う。ゼロ点を変更する場合は両方を揃える。
通常ビルドは停止と状態読出しのみ。明示的に `MAIN1_ALLOW_MIT=ON` としたビルドでも、
最初のenable=0、MITモードの確認、新しい位置、有効なCRCと新しい連番が揃わないと許可しない。
運転時は初期位置を先に送り、軸間100 ms・10 ms以上の再試行間隔で順次許可する。
50 msの指令途絶、CAN1/2のbus-off、故障、新鮮な位置や動作状態の消失で、送信待ち指令を取り消し
停止フレームを送る。CANが切断されたモーターへ停止を届けられる保証はない。
最初はモーターを動かさず通信を確認し、MIT許可前にモーター側の通信断設定も別途検証する。

## Power Board（CAN3、読み取り専用）

[RobStride Power Board公式マニュアル V1.5](../../boards/doc/RobStride_power_board_manual_V1.5.pdf)
のType 02で、Type 03（バッテリー／モーターバス電圧、総電流、温度、故障・出力状態）と
Type 04（4系統の電流）を交互に要求する（各約20 Hz）。IDが既定と異なる場合は
CMakeの `-DMAIN1_POWER_ID=0xNN` を指定する。出力操作や設定変更は送らない。

STM → Orinのバイト164–171は生Type 03、172–179は生Type 04、180–183はType 03の
29-bit CAN arbitration ID、184–185は両応答の年齢（10 ms単位、255=無効）、186は
Type 03/04有効（bit 0/1）とCAN3ヘルス（bit 2）、187は設定されたノードID。
300 ms未受信、またはCAN3がbus-offになると該当テレメトリを無効化する。
CAN3の未接続・応答途絶は、それ単体ではモーター停止の条件にしない。

総電流のCAN ID内ビット範囲とペイロード内の多バイト順は、実機採取で確認するまで未確定。
CLIは既定で生データを表示する。現物で確認できたら `--power-endian little` または `big` で
電圧・枝電流を表示できる。

## IMU取得と姿勢推定（STM内）

- ICM45686は加速度±16 g・ジャイロ±2000 °/s、Low Noise、両方とも公称800 Hz。
  ウォームアップ後、Data ReadyをINT1/PA8へ立ち上がりパルスで通知する。
- PA8の割り込みでTIM5（1 MHz、32 bit）を読んでサンプルに時刻を付ける。
  STMがマスターのSPI2は **21.25 MHz**（170 MHz ÷ 8、VDDIO 3.3 V前提）。
  SPI2 DMAで割り込みステータスを確認・クリアし、続けて加速度・ジャイロ・温度を
  1回のバーストで取得する。時刻はDMA完了時ではなくINT1の時刻。
- 取得データはSTM内の32スロットに一時保存し、メインループで各サンプルを
  [6軸Madgwick](https://x-io.co.uk/downloads/madgwick_internal_report.pdf)に通す。
  生値はSPI1には出さない。Orinには、約100 Hzで更新する
  `latest_100hz()` の最新サンプル時刻・正規化クォータニオン（w, x, y, z）・
  有効フラグだけを返す。20 ms以上新しいサンプルがなければ無効とする。
- 座標はIMU軸基準で、磁気センサなしのため絶対ヨーは求めない。
  TIM5は約71.6分で周回する。Orinとの時刻同期は未実装。

実機ではデバッガで `imu` の `irq_count_`、`max_transfer_us_`、欠落・タイムアウト
カウンタと、`attitude` の `published_` を確認できる。

ホスト側のフレームテスト（ボード不要）：

```sh
c++ -std=c++17 -Wall -Wextra -Werror -I. -IUser tests/ping_protocol_test.cpp -o /tmp/main1-ping-test
/tmp/main1-ping-test
c++ -std=c++17 -Wall -Wextra -Werror -IUser tests/cyclic_protocol_test.cpp -o /tmp/main1-cyclic-test
/tmp/main1-cyclic-test
c++ -std=c++17 -Wall -Wextra -Werror -IUser User/lib/imu/imu_attitude.cpp tests/imu_attitude_test.cpp -o /tmp/main1-imu-test
/tmp/main1-imu-test
c++ -std=c++17 -Wall -Wextra -Werror -IUser tests/status_led_test.cpp -o /tmp/main1-status-led-test
/tmp/main1-status-led-test
python3 -m unittest discover -s tests
```
