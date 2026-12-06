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
| `User/app/joint_layout.hpp` | スロット（=CAN ID）とCANバスの対応、関節ゼロ点・可動域 |
| `User/app/status_led.hpp` | 基板LEDの起動・待機・通信中パターン |
| `User/lib/stm32/` | SPI1スレーブDMA、FDCAN送受信、LED PWM。指令や状態の意味は解釈しない |
| `User/lib/imu/` | ICM45686の取得とMadgwick姿勢推定。公式ドライバ本体は `third_party/icm45686/` |
| `User/lib/protocol/` | 周期SPI v5、RobStride 02、Power Boardのバイト変換。HALに依存しない。`cyclic_protocol.hpp` はOrin側と共有 |
| `host/` | Orin側のSPIリンク（C++、pybind11でPythonへ公開）。ファームと同じヘッダを使う |

CANの実装は現行のRobStride 02とPower Boardのみを置く。旧CANループバックや互換経路は残さない。
`diagnostics/legacy/` にあるのは旧SPIの診断コードとスクリプトで、通常ファームウェアには
リンクしない。現行のOrin用確認ツールは `tools/orin_link.py`（Orin側の実装は `host/`）。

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
ROMブートローダーはSPI1（PA4–PA7）も待ち受けるので、書き込み中はOrinの周期SPIを止める
（`systemctl --user stop pochi-web-api`。書き込み後に `start` で戻す）。

`main1.elf`、`main1.hex`、`main1.bin` が生成される。ビルドのみでは実機に書き込まない。

## Orin ↔ STM：SPI1の周期交換（cyclic SPI v5）

Orinがマスター、STMはMode 0、8 bit、MSB firstのスレーブ。CSを連続してLowにしたまま
**808バイトの全二重転送を10 msごとに1回**行う。8 MHzで約0.8 ms。実機では4/10/16 MHzで
エラー0を確認しており、Orin側の既定は8 MHz。転送間はCS Highのまま5 ms以上あける。

MOSIは毎回MIT目標、MISOは毎回STMが転送前に用意した状態。STMは同じ転送内でCANの応答を
待たない。指令の受理確認には状態の `accepted_command` を使う（トルクON確認とは別）。
状態・IMUの時刻はSTMのTIM5（µs、32 bit）。CANデータには状態時刻からの相対年齢を付ける。
Orinとの時刻同期はしていない。

フレームの定義は [cyclic_protocol.hpp](User/lib/protocol/cyclic_protocol.hpp) の1か所だけで、
STMファームとOrin側の [host/](host/) の両方がこのヘッダをコンパイルする。Python側に
バイト配置の写しは置かない。旧192バイト（v4）以前の形式とは互換性がない。

| バイト | Orin → STM（指令） | STM → Orin（状態） |
| --- | --- | --- |
| 0–3 | `PC`、v5、フラグ（bit 0=停止） | `PC`、v5、`0x80`＋状態フラグ |
| 4–7 | 指令連番、enableマスク（12軸） | 状態連番、受理済み指令連番 |
| 8–15 | 予約、0 | TIM5時刻（uint32）、RUN確認済みマスク、投入対象マスク |
| 16–135 | 10バイト×12軸のMIT目標 | （下の行へ続く） |
| 16–543 | | 44バイト×12軸のモーター状態 |
| 136–137 | LEDテープ1・2（uint8×2） | |
| 544–591 | 0 | IMU：時刻、クォータニオン `w,x,y,z`、角速度[rad/s]、加速度[g]、温度、平均サンプル数 |
| 592–615 | 0 | CAN1〜3：TEC、REC、最後のエラー、状態フラグ、bus-off復帰回数、受信あふれ |
| 616–787 | 0 | Power Board：ノードID、フラグ、受信フレーム6種×16バイト、設定値9個×8バイト |
| 788–803 | 0 | カウンタ：拒否した指令、SPI異常、メインループ最大時間[µs] |
| 804–807 | バイト0〜803のCRC32/IEEE | 同左 |

スロット番号はCANノードID（0〜11）そのもの。SPIの多バイトフィールドはLE（CANの生データには
手を加えない）。連番はuint16で周回する。

MIT目標は `q [rad], dq [rad/s], Kp, Kd, tau_ff [Nm]` の順に16 bit×5。
符号付きの `q,dq,tau_ff` は ±32767 をそれぞれ可動範囲（Calf ±π、Thigh・Hip ±3π/4）、
±44 rad/s、±17 Nmへ線形対応させる。符号なしの `Kp,Kd` は0〜65535を0〜500、0〜5へ対応させる。
`q` はゼロ点（`joint_layout.hpp` の `kZero`）を引いた関節角で、STMが生エンコーダ値へ戻す。

状態フラグのbit 0〜5は「受理済み指令あり／指令有効／MIT有効ビルド／再許可前にenable=0が必要／
IMU有効／CANスキャンビルド」。

モーター状態（44バイト）：Type 2の生8バイト（位置・速度・トルク・温度）、モード2 bit＋簡易故障
6 bit、run_mode、有効な項目のビット、Type 2とType 17位置それぞれの年齢（100 µs単位、
`0xffff`=なし）、Type 21の故障・警告の生8バイト、Type 17で読んだ機械位置・Iq・母線電圧・速度
（float32）、回転数、低速項目の有効ビット。Type 2の数値はSPI転送時に再量子化しない。
トルクOFF中はType 2が来ないので、位置はType 17の機械位置を使い、速度・トルク・温度は
「なし」になる。Iq・母線電圧などの低速項目は1台あたり約0.6秒ごとに更新する。

LEDは `0` 消灯、`255` 全点灯、間は1 kHz PWMのデューティ比を線形に指定する。
TIM2 CH1/PA15 → J8のPWM、TIM2 CH2/PA1 → J9のPWM。PWM入力のあるテープ／ドライバ向けで、
電源端子そのものはPWMしていない。起動時は0、停止指令または50 msのSPI指令途絶でも0になる。
ファームウェア起動前やSTM側が無給電のときは、絶縁ICのデフォルト出力がHighであり、
ソフトウェアでの消灯とは別扱い。

### Orin側のリンク（host/）

[host/](host/) はOrin側のC++実装で、pybind11でPythonへ公開する（`pochi_client._main1_link`）。

- `spi_link.*`：10 ms周期のSPIスレッド（`clock_nanosleep` の絶対時刻、可能なら `SCHED_FIFO`）。
  投入前のenable=0送出、指令期限の監視、STOPのラッチ、指令受理の時刻記録、生フレームの保持。
  Python側が止まると、このスレッドが期限切れでHOLD（目標値の固定）を要求する。
  enableは落とさない。優先度は90で、`tools/orin/setup_orin.sh` がrtprio上限を設定する。
- `state.hpp`：状態フレームの復号。ゼロ点とホスト側の校正オフセットを適用した関節角、
  加速度のm/s²換算、Power Boardの値の解釈。
- `bindings.cpp`：Pythonモジュール。`link_test.cpp`：模擬STMを相手にした単体テスト。

```sh
# リポジトリのルートで
cmake -S pochi_hardware/stm/main1/host -B pochi_hardware/stm/main1/host/build -G Ninja \
  -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build pochi_hardware/stm/main1/host/build
ctest --test-dir pochi_hardware/stm/main1/host/build
```

通常はWeb API（`pochi-web-api.service`）がこのリンクを持つ。SPIを開けるのは1プロセスだけなので、
下の確認ツールやファーム書き込みの前にはWeb APIを止める。

```sh
systemctl --user stop pochi-web-api
uv run python pochi_hardware/stm/main1/tools/orin_link.py --seconds 2   # 12軸・IMU・電源・CANを表示
systemctl --user start pochi-web-api
```

確認ツールはenableマスクを常に0で送る。

## CANとMITの立ち上げ

3バスともClassic CAN、29 bit拡張ID、1 Mbps。

| バス | 接続先 | SPIのスロット（=CAN ID） |
| --- | --- | --- |
| CAN1 | RobStride 02：ID 0〜2（左前脚）、6〜8（右後脚） | 0〜2、6〜8 |
| CAN2 | RobStride 02：ID 3〜5（左後脚）、9〜11（右前脚） | 3〜5、9〜11 |
| CAN3 | RobStride Power Board：既定ID `0xAA` | モーター枠とは別 |

各脚は足先側から Calf・Thigh・Hip の順。この配線はスキャンビルドで実機確認済み
（`-DMAIN1_CAN_SCAN=ON` でビルドしたファームを書き込み、`tools/orin_can_scan.py` で応答IDを一覧する）。

モーターのIDを書き換える機能はない。ゼロ点と可動域は
[joint_layout.hpp](User/app/joint_layout.hpp) の1か所で、Orin側はこのヘッダから取り込む
（`_main1_link.ZERO_RAD` / `JOINT_LIMITS_RAD`）。
通常ビルドは停止と状態読出しのみ。明示的に `MAIN1_ALLOW_MIT=ON` としたビルドでも、
最初のenable=0、MITモードの確認、新しい位置、有効なCRCと新しい連番が揃わないと許可しない。
運転時は初期位置を先に送り、軸間100 ms・10 ms以上の再試行間隔で順次許可する。
enableマスクが変わると全軸をいったん止め、新しいマスクで投入し直す。
1軸ずつ許可している途中のエラーは、送信待ち指令を取り消して全軸へ停止フレームを送る。

全軸の許可が終わったあとは、エラーでトルクを切らない（HOLD）。50 msの指令途絶、
CAN1/2のbus-off、故障、新鮮な位置や動作状態の消失、またはホストの要求（指令フラグbit1）で、
全軸の目標を直前の位置とゲインに固定し（速度・トルクの上乗せは0）、送り続ける。停止フレームは
送らず、以後の目標値は無視する。状態フラグbit6（`kHold`）で通知する。
解除は、解除フラグ（指令フラグbit2）付きのenable=0か、STOPだけ。フラグのないenable=0は
再起動直後のホストも送るため、解除とみなさない。Orinが止まったままの場合、トルクを切る手段は
電源だけになる。この動作はトルク許可ビルドでのみ起き、実機ではまだ検証していない。
最初はモーターを動かさず通信を確認し、MIT許可前にモーター側の通信断設定も別途検証する。

bus-offになったバスは、送信待ちを取り消したうえで200 msごとに復帰を試みる。
復帰回数と受信あふれは状態フレームのCANブロックで読める。

## Power Board（CAN3、読み取り専用）

[RobStride Power Board公式マニュアル V1.5](../../boards/doc/RobStride_power_board_manual_V1.5.pdf)
のType 02で、Type 03（バッテリー／モーターバス電圧、総電流、温度、故障・出力状態）と
Type 04（4系統の電流）を25 msごとに交互に要求する。加えて500 msごとに1件、Type 05
（バージョン）とType 07（設定値9個の読み出し）を順に要求する。IDが既定と異なる場合は
CMakeの `-DMAIN1_POWER_ID=0xNN` を指定する。出力操作（Type 01）や設定書き込み（Type 08）は
送らない。

STMは解釈せず、受信フレームを種類ごと（Type 03/04/05/06/07/08）に最新1件ずつ、
29 bitのCAN IDと生8バイト、年齢（10 ms単位）、受信数とともにOrinへ渡す。設定値は
番号・年齢（100 ms単位）・生4バイト。Type 03/04は300 ms、バージョンと設定値は30秒未受信、
またはCAN3がbus-offになると無効にする。CAN3の未接続・応答途絶は、それ単体ではモーター停止の
条件にしない。

実機（PBV1.05）で確認した読み方（Orin側 `host/state.hpp` が適用）：

- 16 bitの値はビッグエンディアンで0.01単位（電圧[V]、電流[A]、温度[°C]）。
- 総電流はType 03のCAN ID下位16 bit ×0.01 A。
- 故障・出力状態はType 03のバイト5〜7（ビッグエンディアン24 bit）。bit 20〜23が
  12V／ソフトスタート／VMBUS／24V出力のON。
- 設定値の読み出し応答はマニュアルのType 08ではなく **Type 07** で返る。uint8の設定値は
  生4バイトの先頭、floatの設定値はリトルエンディアンfloat32。

## IMU取得と姿勢推定（STM内）

- ICM45686は加速度±16 g・ジャイロ±2000 °/s、Low Noise、両方とも公称800 Hz。
  ウォームアップ後、Data ReadyをINT1/PA8へ立ち上がりパルスで通知する。
- PA8の割り込みでTIM5（1 MHz、32 bit）を読んでサンプルに時刻を付ける。
  STMがマスターのSPI2は **21.25 MHz**（170 MHz ÷ 8、VDDIO 3.3 V前提）。
  SPI2 DMAで割り込みステータスを確認・クリアし、続けて加速度・ジャイロ・温度を
  1回のバーストで取得する。時刻はDMA完了時ではなくINT1の時刻。
- 取得データはSTM内の32スロットに一時保存し、メインループで各サンプルを
  [6軸Madgwick](https://x-io.co.uk/downloads/madgwick_internal_report.pdf)に通す。
  Orinには、約100 Hzで更新する `latest_100hz()` の最新サンプル時刻・正規化クォータニオン
  （w, x, y, z）・有効フラグに加えて、直近10 msのサンプルを平均した角速度[rad/s]と
  加速度[g]、温度、平均したサンプル数を返す。20 ms以上新しいサンプルがなければ無効とする。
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
# Orin側リンクの単体テスト
ctest --test-dir host/build
```
