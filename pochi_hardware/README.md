# Pochi Hardware

Pochiの回路、main_1 STM32ファームウェア、Orin側のホストソフト（SPIリンク、Python API、
Web API、Web joint viewer）をまとめています。

## 構成（2026-12-06〜：Orin + main_1 STM32のみ）

```text
ブラウザ / 歩行・起立スクリプト / 他のPC
      │  WebSocket :8765  (/ws = JSON, /control = バイナリ)、GET /health
pochi_hardware.web.server            Python。安全判定・校正・ログ
      │  pochi_client.PochiClient
pochi_client._main1_link             C++ (pybind11)。100 HzのSPIスレッド、
      │                              指令途絶の監視、ゼロ点補正
      │  SPI1 /dev/spidev0.0  808バイト全二重・10 ms周期 (cyclic SPI v5)
main_1 STM32G474
      ├ CAN1  モーター ID 0-2, 6-8
      ├ CAN2  モーター ID 3-5, 9-11
      ├ CAN3  RobStride Power Board（読み取りのみ）
      └ SPI2  ICM-45686 IMU
```

- SPIを開くのは `pochi_hardware.web.server` の1プロセスだけです。ほかのプログラムや
  ほかのPCはポート8765のAPIだけを使います。
- Teensy、USBブリッジ、UDP 15000/15001は廃止しました。
- SPIフレームの定義は [`cyclic_protocol.hpp`](stm/main1/User/lib/protocol/cyclic_protocol.hpp)
  の1か所で、STMファームとOrin側モジュールの両方がこのヘッダをコンパイルします。
  ファームの詳細と書き込み手順は [`stm/main1/README.md`](stm/main1/README.md) を参照。

### セットアップ（Orin）

```bash
cd ~/Pochi
uv sync

# C++のSPIリンクをビルド（pochi_client/_main1_link*.so ができる）
cmake -S pochi_hardware/stm/main1/host -B pochi_hardware/stm/main1/host/build -G Ninja \
  -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build pochi_hardware/stm/main1/host/build
ctest --test-dir pochi_hardware/stm/main1/host/build

cd pochi_hardware/web
npm install
npm run build
```

`cyclic_protocol.hpp` を変えたら、STMファームとこのモジュールの両方をビルドし直します。

### 起動

通常はユーザーサービス `pochi-web-api.service`（API）と `pochi-web-ui.service`（画面）が
動いています。手動で起動する場合：

```bash
cd ~/Pochi
uv run python -m pochi_hardware.web.server --host 0.0.0.0 --port 8765

cd pochi_hardware/web
npm run start -- --ip 0.0.0.0 --port 3000
```

状態確認は `http://127.0.0.1:8765/health`（12軸・IMU・電源ボード・CANバスの状態）、
画面は `http://<Orin>:3000` です。ポート3000と8765は信頼できるLAN内だけで使い、
インターネットへは公開しません。

ロボットなしで画面やAPIを開発するときは、模擬リンクで起動できます（Mac等でも動きます）。

```bash
uv run python -m pochi_hardware.web.server --sim
```

SPIリンクの優先度: SPIスレッドはSCHED_FIFOの優先度90（`--rt-priority`）で動きます。
これにはユーザーサービスのrtprio上限が必要で、`stm/main1/tools/orin/setup_orin.sh` が
`/etc/systemd/system/user@.service.d/pochi-rtprio.conf`（`LimitRTPRIO=99`）を置きます。
上限がない場合は通常の優先度のまま動き、画面の「電源」パネルと `stats.realtime` に
「無効」と出ます。

### Viewer controls and safety

- 左の3Dモデルは12軸の実角度を常時反映します。ドラッグで視点回転、スクロールでズーム、関節をクリックすると選択できます。
- 右の関節一覧または3Dモデルから1軸を選び、スライダーでMIT controlの目標角を更新します。
- `TORQUE ON`は全12台の現在角を初期目標に設定してから全軸をEnableします。
- 全12台から有効な位置が返り、故障がなく、CAN1/CAN2が正常で、STMファームがトルク許可ビルド
  （`MAIN1_ALLOW_MIT=ON`）のときだけ`TORQUE ON`できます。許可のないファームでは画面に
  `FIRMWARE TORQUE LOCKED` と表示されます。
- 最後のWeb画面を閉じた場合、APIはトルクを切らず目標値を固定します（下の `HOLD`）。
  APIを正常終了（`systemctl --user stop/restart`）したときは全軸Disableします。
- 可動域はHip/Thighが±135°、Calfが±180°で、STMファームの `joint_layout.hpp` と同じ値です。
- 上部の「電源」ボタン（バッテリー電圧を表示）で、Power Boardの電圧・電流・出力状態・設定値・
  受信した生フレーム、CAN1〜3の状態、SPIリンクの統計を確認できます。読み取り専用です。

### Client API

ほかのプログラムからは通常ポート8765のAPIを使います。`PochiClient` はAPIサーバー自身が
使うクラスで、SPIを直接開くため、APIサーバーを止めているときだけ単独で使えます。

```python
from pochi_client import JOINT_BY_NAME, JointTarget, PochiClient

with PochiClient() as robot:                 # トルクは入れない
    state = robot.wait_for_state(timeout=1.0)
    print(state.motors[2].position_rad, state.imu.quaternion_w, state.power.battery_voltage_v)

    targets = [JointTarget(position_rad=m.position_rad, kp=14.0, kd=0.5) for m in state.motors]
    robot.command(targets, [JOINT_BY_NAME["front_left_hip"].motor_id])  # 12軸の目標と、駆動するID
    robot.disable_all()
```

`RobotState`（[`state.py`](client/pochi_client/state.py)）は12軸（CAN ID順）、IMU、CANバス、
Power Boardを持ちます。ロボットが報告していない値は0ではなくNaNです。

### Joint layout

脚とCAN IDの対応です。各脚では足先側からIDが増えます。SPIフレームのスロット番号、
APIの配列の並びはすべてこのCAN ID順（0〜11）です。

| Leg | Hip | Thigh | Calf | CANバス |
| --- | ---: | ---: | ---: | --- |
| Front left | 2 | 1 | 0 | CAN1 |
| Rear left | 5 | 4 | 3 | CAN2 |
| Rear right | 8 | 7 | 6 | CAN1 |
| Front right | 11 | 10 | 9 | CAN2 |

歩行ポリシーの関節順（`FL_hip_roll, FL_hip_pitch, FL_knee, FR_…, RL_…, RR_…`）はCAN IDで
`2,1,0, 11,10,9, 5,4,3, 8,7,6` に対応します。この対応とゼロ点・可動域は
[`test_policy_joint_mapping.py`](test/test_policy_joint_mapping.py) で固定しています。

Web画面には誤認防止のためCAN IDを常時表示します。

### テストとWebビルド

```bash
cd ~/Pochi
uv run pytest -q                                   # ロボット不要（模擬リンクを使用）
ctest --test-dir pochi_hardware/stm/main1/host/build

cd pochi_hardware/web
npm run build
```

### Teensy構成からの変更点（APIを使う側が知っておくこと）

- 状態の更新は100 Hz（以前は200 Hz）。IMUは直近10 msの平均を100 Hzで返します
  （センサーはICM-45686に変わりました）。
- 速度・トルク・温度はモーターを駆動している間だけ届きます。トルクOFF中は位置のみで、
  それ以外は `null`（NaN）です。モーター電流Iqと母線電圧は各モーター約0.6秒ごとの更新です。
- **エラー時はトルクを切らず、目標値を固定します（`HOLD`）。** 全軸の投入が終わったあとに
  モーター1台の故障・無応答・RUN状態の喪失、CAN1/2のbus-off、50 msの指令途絶のどれかが
  起きると、STMは全軸へ直前の目標位置とゲインを送り続けます（速度とトルクの上乗せは0）。
  停止フレームは送りません。その後の目標値は無視され、`safetyState` は `HOLD`、状態の
  `hold` が真になります。故障した軸自身はモーター内部の保護で止まります。
- `HOLD` を終わらせるのは `TORQUE OFF` と `E-STOP` だけです。エラーが消えても、APIが
  再起動しても続きます（再起動直後のAPIが送るenable=0では解除されません）。
  **Orinが止まった場合にトルクを切る手段は電源スイッチだけ**で、固定中は電流が流れ続けます。
- 制御プログラムの切断・指令途絶（100 ms）、不正な指令、最後のWeb画面を閉じたときも、
  APIはトルクを切らず同じ `HOLD` を要求します。
- 1軸ずつ投入している途中のエラーだけは、従来どおり全軸を止めます。
- ホスト側の `FAULT DAMPING` は歩行スクリプトが中断時に要求する別の状態で、ゲインを
  Kp=0 / Kd=3 に固定して再投入を禁止します。
- 駆動するモーターの集合を変えると、STMはいったん全軸を止めてから新しい集合を投入し直します。
- `/control` の状態メッセージは形式が変わりました（`PSTA` version 2）。別のPCで歩行スクリプトを
  動かす場合は、そのPCの `pochi_client` もこのリビジョンに更新してください。
  遅延計測のキーは `udp_sent_ns` から `spi_sent_ns` に変わっています。
- `/ws` と `/health` には `power`、`buses`、`firmwareAllowsTorque`、モーターごとの `canBus` が増えました。
- 連続ログは `logs/telemetry/main1/*.pchi`（`PCHILOG2`、808バイトの生フレーム）です。
  以前の `.pchi` は新しいツールでは読めません。

以下の日付つきの節は、その時点の記録です。2026-12-06より前の節に出てくるTeensy・UDP・
200 Hz・908バイトといった記述は旧構成のもので、現行の構成は上のとおりです。

## Jetson Orin NanoのSPI0ピン設定

> 現在のOrinではこのサービスは入れていません（`systemctl` で not-found）。40ピンの設定は
> [`stm/main1/tools/orin/`](stm/main1/tools/orin/) のデバイスツリーオーバーレイで行っています。
> 以下は以前の手順の記録です。

`systemd/pochi-spi0-pinmux.service`は、Jetson Orin Nanoの40ピンヘッダーにある
SPI0をPochi用に設定します。

使用する物理ピンは次の4本です。

| 物理ピン | 信号 |
| --- | --- |
| 19 | SPI0 MOSI |
| 21 | SPI0 MISO |
| 23 | SPI0 SCK |
| 24 | SPI0 CS0 |

### インストールと有効化

以下は、この`pochi_hardware`ディレクトリで実行します。

```bash
sudo install -o root -g root -m 0644 \
  systemd/pochi-spi0-pinmux.service \
  /etc/systemd/system/pochi-spi0-pinmux.service

sudo systemctl daemon-reload
sudo systemctl enable --now pochi-spi0-pinmux.service
sudo systemctl restart pochi-spi0-pinmux.service
```

状態を確認します。

```bash
systemctl is-enabled pochi-spi0-pinmux.service
systemctl is-active pochi-spi0-pinmux.service
```

それぞれ`enabled`と`active`になれば設定完了です。

### STM32との通信確認

STM32へSPIエコーファームウェアを書き込んだ状態で、Orinから20 MHzのテストを
実行します。

```bash
cd ~/pochi
./orin_spi_test /dev/spidev0.0 20000000
```

成功時は次のように表示されます。

```text
TX=DE AD BE E1  ECHO=DE AD BE E1
PASS: STM32 echoed the Orin request
```

### 停止とGPIO設定の復元

サービスを停止すると`ExecStop`が実行され、SPIパッドを開発用Orinで取得した
元のGPIO設定へ戻します。

```bash
sudo systemctl disable --now pochi-spi0-pinmux.service
```

サービス自体も削除する場合は、停止後に次を実行します。

```bash
sudo rm -f /etc/systemd/system/pochi-spi0-pinmux.service
sudo systemctl daemon-reload
```


## LP-ACRL V19の歩行・コントローラ入力（2026-10-09）

`src/run_walk_hardware.py` の既定モデルはLP-ACRL V19/model5999です。
推論は50 Hzのまま、歩行位相の入力は1.5 Hzに変更しました。停止時には位相を
ゼロへ戻し、再発進は位相0から開始します。12行動を±4に制限して基準姿勢から
0.25 rad/行動単位の関節目標へ変換し、前回行動は方策の座標のまま観測に戻します。
モデルの正規化、関節のcanonical→motor変換、チェックポイントのハッシュを確認します。

F710は `/dev/input/js0`。LBを押しながら左スティックで前後・左右、右スティックで
旋回します。LBを離すと指令ゼロ、D-pad上下で速度比率を10%ずつ調整します。
Space停止後はLBをいったん離すまでゼロを維持します。接続時にLBが押されている
場合も、一度離してから操作してください。
STARTを押すたびにダンピングON/OFFを切り替えます（歩行中はキーボード[d]も同じ）。
ダンピング中は方策を止め、kp=0・kd=3.0とします。解除後は速度指令をゼロにし、
LBを押している場合は一度離してから操縦を再開します。立ち上がり中もSTARTが使え、
解除すると計測姿勢から立ち上がりをやり直します。

速度比率の初期値は50%。100%時の指令上限は前後±0.5 m/s・左右±0.3 m/s・
旋回±0.6 rad/sで、初期操作ではそれぞれ±0.25・±0.15・±0.30です。
`--command-max-vx`、`--command-max-vy`、`--command-max-wz`、
`--joystick-speed-limit` で調整できます。学習課題の上限は安定歩行の保証値ではありません。

モーターへの通信を開かず、コントローラと合成観測で入力・推論だけを確認する場合:

```bash
cd /home/continue/Pochi
.venv/bin/python pochi_hardware/src/run_walk_hardware.py \
  --mode command-test --duration 30 --log-file logs/v19_command_check.json
```

実機でのdryrunは `--mode dryrun`。モーター12台とIMUの有効な応答が必要です。
実機歩行は基準姿勢で立った状態の `--mode walk --yes`、起立からの引き継ぎは
`--mode standup-walk --yes` です。今回の動作検証ではモーターを動かしていません。
ゲインの既定値は、ユーザーの既存実機設定に合わせてkp=140・kd=1.5、
`--damping-kd` は3.0です。CLIで上書きできます。既定のモデルはV19のままです。

```bash
.venv/bin/python pochi_hardware/src/run_walk_hardware.py --mode standup-walk --yes
```

CSV記録が必要なら `--log-file /home/continue/walk_log2.csv` を付けてください。

以前のモデルは `--policy-profile deliberate` で選択できます。この場合は従来の
2.8秒周期と速度指令範囲を使います。V19のモデルは
`pochi_rl/exports/lp_acrl_v19_model5999/` に保存しています。

2026-10-09のF710実操作記録: `logs/v19_gamepad_live_check_2026-10-09.json`。
6000サンプル、約50 Hz、前後・左右・旋回の正負全方向、LBを離したときの停止、
速度指令から方策入力への反映を確認しました。回帰テスト38件を通過しました。


## 実機速度推定の振動対策（2026-10-09）

Jetsonの `pochi_rl/control/state_estimator.py` は `robust-contact-v1` です。
接地ONは荷重代理値が3 Nm以上で60 ms続いた場合、OFFは1.8 Nm未満で40 ms
続いた場合に切り替えます（`--contact-torque-threshold` に比例）。複数の脚の
推定速度が互いに0.25 m/s以内で一致する組を使い、孤立した脚は120 msの接地
継続と低い信頼度で扱います。Kalman観測の外れ値を除き、脚による補正を2 m/s²、
方策へ渡す速度の変化を3 m/s²に制限し、4 Hzの平滑化を行います。ゼロ指令でも
実際の速度をゼロ固定せず、正負の移動と旋回を検証します。

CSVにはIMU加速度・クォータニオン・平滑化前速度・脚別接地判定・採用した脚・
観測の不一致量・更新からの経過時間・状態/モーターの通信年齢を追加しました。
メタデータには推定器の版と全設定が入ります。既定ゲイン140/1.5、ダンピング3.0、
START操作とV19モデルは維持しています。

```bash
.venv/bin/python pochi_hardware/src/run_walk_hardware.py \
  --mode standup-walk --yes --log-file /home/continue/log_estimator_fixed.csv
```

修正前の失敗CSVは加速度を記録していなかったため、元のKalman更新を逆算して
加速度入力を再構成しました。同じ記録済みの関節/IMU軌道で比較すると、接地変化は
33→11回、速度入力の差分RMSは約86%減、目標角度の差分RMSは約31%減です。
この比較は実機の閉ループ歩行の安定性を保証しません。比較スクリプトと結果は
`logs/v19_estimator_fix_20261009/`、失敗ケースの回帰データは
`pochi_hardware/test/data/v19_standing_oscillation_20261009.npz` に保存しています。

Pythonの循環参照回収による約150 msの停止も確認したため、回収はトルク要求前に
実行し、モーター制御中の自動回収を休止します。トルクOFFと接続の終了後に元の
状態へ戻します。通常の参照カウントによる解放は継続します。


### コントローラーでポーズ・オート屈伸 (2026-10-09)

歩行と同じプロセス・同じWebSocketで、既存の屈伸ポーズを選べます。
別の屈伸スクリプトを同時に起動する必要はありません。

```bash
.venv/bin/python pochi_hardware/src/run_walk_hardware.py \
  --mode standup-walk --yes --log-file /home/continue/log_poses.csv
```

| ボタン | 動作 |
| --- | --- |
| A | 立ち姿勢へ移り、歩行ポリシーを止めてその姿勢を保持 |
| B | しゃがみ姿勢へ移り、保持 |
| X | 伏せ姿勢へ移り、保持（立ち姿勢からはしゃがみを経由） |
| Y | オート屈伸ON/OFF。立つ↔しゃがむを反復 |
| RB | 立ち姿勢へ戻ってから歩行ポリシーを再開 |
| START | ダンピングON/OFF。オート屈伸も解除 |
| LB＋スティック | 歩行モードで速度指令。復帰後はLBを一度離す |

ポーズボタンはLBを押さずに使えます。初回立ち上がり中のポーズ入力は
捨て、立ち上がり完了後に新しく押したボタンのみ受け付けます。
長押し・起動時のボタン状態ではモードを切り替えず、短い押下も取りこぼしません。
各隣接ポーズの遷移が終わってから次の遷移へ進み、途中の押し直しで角度が飛ぶのを防ぎます。
最初の整列は1秒、立つ↔しゃがむは5秒、伏せる↔しゃがむは2.5秒、
オートの端点保持は0.3秒です。端点で実測の追従誤差が5度未満になるまで
次の段への移動・自動反転・歩行復帰を待ちます。速度指令は屈伸中ゼロです。
伏せ姿勢の既存定数で制限を少し超えていた関節は、軌道を作る前に制限内へ収めます。

STARTはポーズボタンより優先し、ダンピング中のポーズ入力は捨てます。
ポーズ中にダンピングを解除した場合、実測姿勢から近いポーズへゆっくり整列して保持し、
自動反復は再開しません。歩行へ戻すにはRBを押します。
コントローラー切断時は自動動作を止めて直前の目標角度を保持します。
キーボードでも [1]立つ、[2]しゃがむ、[3]伏せる、[4]オート屈伸、[r]歩行復帰、
[space]屈伸の停止、[d]ダンピングが使えます。

割り当ては `--pose-button BUTTON=ACTION` を繰り返して変更できます。
BUTTONは A/B/X/Y/RB/BACK、ACTIONは stand/crouch/down/auto-squat/walk/none。
STARTとLBは予約済みです。例：AとBを入れ替え、BACKにもオート屈伸を割り当てる場合：

```bash
.venv/bin/python pochi_hardware/src/run_walk_hardware.py \
  --mode standup-walk --yes \
  --pose-button A=crouch --pose-button B=stand --pose-button BACK=auto-squat
```

時間は `--stand-crouch-duration` / `--crouch-down-duration` /
`--pose-entry-duration` / `--auto-squat-hold`（秒）で変更できます。
`--mode command-test --duration 20 --log-file /home/continue/pad_poses.json`
ならモーターに接続せずボタンの `pose_actions` を確認できます。
CSVのmodeにはpose-stand/pose-crouch/pose-down/auto-squat/pose-pausedを記録し、
ボタン割り当てと時間はmeta.jsonへ保存します。

実装の検証はモーターに送信しない軌道・イベント再生・模擬歩行ループで実施しています。
実機でのポーズ・屈伸の動作確認は未実施です。


## Walking control transport (2026-10-10)

Walking and stand-up now default to `ws://127.0.0.1:8765/control`.
The browser/visualizer continues to use `/ws` and the same web server.
The dedicated controller sends one complete 12-joint binary frame per 50 Hz
control tick, ordered by CAN ID 0..11. The server validates/clamps all targets
before atomically replacing the UDP command. New frames wake the 200 Hz UDP
transmitter immediately. The server independently forwards CRC-checked raw
Teensy state at 200 Hz without constructing JSON for each control command.
Gains are also updated as a complete command frame. Legacy `/ws` clients can
send one JSON `targets` message with twelve CAN-order `positionsRad` values.

Only one dedicated controller may connect, and torque must be off on entry.
While connected, browser target/gain/torque-ON commands are rejected;
browser TORQUE OFF and E-STOP remain available. Closing a browser does not
stop the active controller. Losing the controller always disables torque,
even if the browser remains connected. Missing controller commands for
100 ms also disables torque. The UDP sender enforces this timeout on its
own thread, including a stalled web event loop. Arming sends explicit
keepalive messages during staggered CAN enables. Target frames never re-arm
a stopped robot; a fresh explicit torque-ON is required. In walk / standup-walk,
loss of enabled torque stops motion and latches fault damping while the process
and diagnostics stay alive (see the fault-damping section below).

The normal command on the Jetson is unchanged:

```bash
cd ~/Pochi
.venv/bin/python pochi_hardware/src/run_walk_hardware.py \
  --mode standup-walk --yes --log-file /home/continue/log_control_path.csv
```

Defaults remain the existing V19 policy, kp=140, kd=1.5, damping kd=3,
and the existing F710 START damping / pose assignments. The GUI is available
at http://<orin-host>:3000; operator stop controls remain on this server.

Per-tick CSV rows are now serialized/flushed by a bounded background writer.
Explicit stop cleanup disables torque first, then drains CSV; walk ABORT keeps
logging in fault damping until that stop. A disk stall
never makes command production wait for a flush. Queue overflow or write
failure is reported at shutdown; a hard process/power failure may lose the
last roughly 100 ms of buffered records under normal storage throughput;
a queued backlog can increase that loss. New `ack_*` columns identify the
acknowledged request sequence and timestamps; these refer to the echoed
request, not necessarily the row's newly computed action. Estimator and actor
compute time are logged separately. All timestamps use Jetson CLOCK_MONOTONIC
nanoseconds; subtraction across different hosts is invalid.

For a passive transport / CPU-workload check (no `--yes`, never arms motors):

```bash
.venv/bin/python pochi_hardware/src/measure_control_latency.py \
  --ticks 500 --with-policy --contact-load --passive-targets \
  --output logs/control_path_latency.json
```

`--passive-targets` sends only measured positions with all motor-enable flags
off, using the same full target path as walking. Computed policy actions are
discarded. `--contact-load` supplies synthetic joint torques only to exercise
estimator contact-update CPU work; it sends no torques to motors. Without
`--passive-targets`, the tool only traces unchanged disabled commands.

Stage timings distinguish request generation, API receipt, UDP enqueue,
first echoed acceptance by Teensy, host state receipt, and policy-side receipt.
The echo measures USB/Teensy command acceptance and return telemetry, **not
CAN completion or physical motor response**. Sensor feedback age and sample
holding, 50 Hz sampling, the estimator's 4 Hz velocity filter (about 40 ms
time constant), and mechanical response remain distinct sources of delay.
This deployment does not change the policy, estimator filtering, gains,
firmware, or gait; physical walking stability still requires an operator test.


Validated deployment: hardware tests 143 passed; model hash unchanged.
`logs/control_path_20261010/final_production.json` records 500 disabled target
frames with the real one-thread inference setting, synthetic contact workload,
and full CSV output: all 500 echoes observed, zero compute cycles over 20 ms.
Request-to-Teensy echoed acceptance: median 6.29 ms, p95 7.89 ms, max 10.80 ms.
CPU compute/enqueue/log-row work: median 6.30 ms, p95 10.35 ms, max 12.54 ms.
The unchanged firmware schedules one of twelve CAN motors per 1 ms slot;
a full round is nominally 12 ms. This scheduling and actual motor response
are not included in the accepted-command echo as proof of actuation.

## Pochi Control manual joint-zero calibration

Open `http://<orin-host>:3000`, then **キャリブレーション**.
With torque OFF, support the body with all feet clear of the floor. All 12 motors
must have fresh READY feedback, and no walking controller may own `/control`.
Check the support checkbox and press **開始：ゆっくり伸ばす**. The service first
holds the live pose while arming all motors, then extends toward joint angle 0.
Use each motor's left/right arrows to decrease/increase the target by 0.1, 0.5,
or 1 degree. Positive rotation follows the motor's existing joint convention;
it is not the same physical direction on every leg. Manual trim is ±15 degrees.

After visually aligning all joints straight downward, check the alignment box
and press **この姿勢をゼロ点として保存・トルクOFF**. The service averages 30 distinct
stationary feedback packets, disables torque, waits for the firmware OFF
acknowledgement, then atomically saves `pochi_hardware/calibration/joint_zero.json`.
Existing files receive timestamped `.bak` copies. Corrections accumulate across
calibration sessions and are limited to ±30 degrees relative to the original
firmware reference. To revert, stop torque and the API, restore a backup (or move
the JSON aside to use the original reference), then restart the API.

The API applies the same correction to JSON telemetry, binary `/control` feedback,
and outgoing MIT positions; walking through this API therefore uses calibrated
coordinates after reconnecting. Standalone UDP PochiClient tools default to the
original firmware coordinates; pass `calibration_path` explicitly if needed.
Firmware mechanical zero and the Teensy's reference table are not rewritten.
Changing the original reference requires reviewing/recreating this calibration.

Calibration uses kp=14, kd=0.5, target slew 10 degrees/sec, and a sampled estimated
PD demand bound of 3 Nm. This bound is not a motor current limiter. If the torque
bound and slew bound conflict, the feasible PD target takes priority. Browser
heartbeats expire after 1 second; the client sender watchdog also disables commands
if the API loop stalls. Browser-owner disconnect, stale/faulted motor feedback,
TORQUE OFF or E-STOP stop the session; restarting requires an explicit start.


Passive-feedback correction (2026-10-13): velocity/torque telemetry is intentionally
unavailable while firmware torque is OFF. Calibration startup and OFF-confirmed
saving therefore validate fresh encoder positions without requiring velocity.
During staggered arming, the live pose is held until all motors report RUN and
finite velocity. Extension, adjustment and capture still require measured velocity;
missing active data stops torque. Encoder errors now include CAN ID/joint name,
fault code, receive age or the missing measurement.


Live-test correction: manual adjustment unlocks when the target ramp reaches zero,
even with static tracking error at low gains. Saving requires the target ramp to
finish and a 30-packet measured-position window spanning at most 0.5 degrees per
joint; velocity must remain finite and below 0.3 rad/s. Reported velocity jitters
around zero on the hardware, so the original 0.03 rad/s threshold was unsuitable.
Saving continues to use measured angle, never commanded angle; visually aligning
the legs before saving remains necessary. UINT32_MAX encoder age is displayed as
"encoder feedback not yet received", rather than a fictitious multi-hour age.


CAN receive-age correction: a CAN interrupt can update `last_rx_us` after a loop
has sampled `now_us`. Unsigned subtraction then reports a near-UINT32_MAX age
and falsely disconnects a motor. Every CAN freshness check now snapshots the
receive timestamp and, for a wrapped/negative difference, resamples the clock
after that snapshot. Genuine long stale ages are preserved; the 250 ms timeout
is unchanged. Telemetry uses one age value for both CONNECTED and age fields.
Native C++ tests cover ISR timing, timer rollover and real stale/long stale data.


## Recorded deployment and repository layout (2026-10-14)

The current hardware changes are grouped on `hardware/calibration-walk-20261014`:
CAN encoder receive-age handling, calibrated binary control and manual joint
calibration, contact odometry, and guarded walking with gamepad poses, stationary
IMU zeroing and retained fault diagnostics. Validation: 278 hardware tests passed
without commanding the robot. This repository cleanup does not flash firmware,
restart services, enable torque or modify the control behavior.

Small immutable TorchScript deployment models and their exact contracts are
versioned together with the pinned loaders under `pochi_rl/exports/`. Larger PPO
checkpoints, training videos, hardware CSVs and virtual environments stay outside
Git. Machine-specific `pochi_hardware/calibration/joint_zero.json` and its backup
are retained on this robot and ignored by Git; preserve them when cloning or
deploying on the same robot. Generated `*.tsbuildinfo` files are also ignored.

The active operator-selected policy is `v19_walk_stop_4000`, with kp/kd 140/1.5,
estimated target torque guard 16 Nm and target slew 6 rad/s. Start on the robot:

```sh
cd ~/Pochi
./pochi_hardware/run_v19_walk_stop.sh --mode standup-walk --yes --joystick-speed-limit 0.2
```

Logs: `logs/v19_walk_stop_4000/`. Deployment evidence:
`logs/v19_walk_stop_deployment_20261014/`. The first run
`20261014_103816.csv` stopped at 94.28 s because full state telemetry was stale
for 100 ms. The last observed tilt was 2.47 degrees and received motor fault
codes were zero. The cause of the telemetry interruption is not established;
this repository cleanup does not resolve that failure.


## RS02 parameter-dump label correction (2026-10-14)

On the Orin host, the motor model labels in
`calibration/robostride_parameters/robostride_parameters_20260905.{json,log}` and
`calibration/robostride_parameters/robostride_parameters_20260905_valid.{json,log}`
(moved there from `firmware/teensy41_test/dumps/` when the Teensy firmware was removed)
were corrected from `RS03` to `RS02`. Only the JSON `motor_model` field and the
log `DUMP_BEGIN` model label changed; captured parameter values and timestamps
were preserved. The capture script and normal Teensy firmware already use RS02.
This correction does not constitute a fresh motor-parameter readout.


## Continuous telemetry and motor-current capture (2026-10-15)

The web API automatically records every received, CRC-checked raw Teensy state
under `logs/telemetry/*.pchi`, independently of browser/controller connections.
Each record contains host wall-clock and monotonic receipt timestamps plus the
unchanged 908-byte state (positions, velocities, torque, current, commands, IMU,
fault bits and safety flags). Positions in this capture are Teensy coordinates,
before host calibration offsets. Format details are in `logs/telemetry/format.json`.

Disk output uses a bounded background queue and rotates 16 files of at most
32 MiB each (512 MiB total, approximately 48 minutes at the measured 200 Hz).
Old capture files are deleted first, including across API restarts. Disk stalls
never wait in the command or state receiver; `GET /health` and browser state
expose `telemetryLog` with the active path, written/dropped packet counts and
storage errors. This directory is local to the Orin, not the browser PC.

The Teensy requests filtered Iq (`0x701A`) round-robin, at most one read every
5 ms, using only the 500–750 us idle window after a normal 1 ms CAN slot. This
is nominally 16.7 Hz per motor and at most 400 additional CAN frames/s including
replies (roughly 6% of a 1 Mbit/s bus including conservative frame overhead).
The existing command-slot period and USB packet size do not change. Missing or
older-than-120-ms current reads are NaN, not zero. JSON uses `iqCurrentA`; the
selected joint shows Motor Iq, and walking CSV adds `iq_current_a_<joint>`.
Filtered Iq is not DC supply current or an instantaneous phase-current peak;
these logs cannot guarantee the exact current at an overcurrent trip.

Export raw captures to per-motor CSV on the Orin:

```sh
.venv/bin/python -m pochi_client.telemetry_log logs/telemetry/*.pchi --output /tmp/pochi-telemetry.csv
```

Validation: 58 related tests, Teensy build/upload and frontend typecheck/build
passed. A torque-off, 300-tick estimator/policy/CSV workload gave p95 compute
10.73 -> 10.82 ms, command acceptance echo 8.84 -> 9.01 ms, no post-change
20 ms compute overruns and no telemetry/storage drops. This is a passive test,
not a walking stability test. Evidence: `logs/current_telemetry_20261015/`.
Calibration SHA256 remained
`d83b9ca9da9831314251c9dff25cc7ffdd48e355f85b3e143ea6187403c4208d`.

The PlatformIO upload attempt entered HalfKay but failed during programming.
A direct retry succeeded using the explicit Teensy 4.1 target:
`/home/continue/.platformio/packages/tool-teensy/teensy_loader_cli --mcu=TEENSY41 -v -w .pio/build/teensy41/firmware.hex`
from the firmware directory, with torque OFF. Restart the bridge/API after USB
re-enumerates and verify 12 motors, IMU, torque OFF and zero faults.

### 歩行・起立歩行の異常時ダンピング（2026-10-15）

`run_walk_hardware.py` の `walk` / `standup-walk` は、ABORT後に制御接続とログを維持し、
`FAULT DAMPING` で待機する。Teensyも稼働中のモーター故障・CAN応答断・RUN状態喪失を
検出すると、Pythonの応答を待たず同状態へ入る。

- 既にRUN中で正常な軸だけを Kp=0 / Kd=3、目標速度=0、フィードフォワードトルク=0 にする。
- 故障・応答断・未起動の軸はOFF。故障解除やEnableを送らず、復帰した軸も自動で再ONしない。
- 歩行方策・姿勢操作・START / `d` によるゲイン復帰をロックする。
- CSVは `mode=fault-damping` に、原因・関節状態・故障・実電流を継続記録する。
  IMU欠落を許容し、CSV出力が失敗してもダンピング待機を続ける。常時Telemetryも継続する。
- `q` / Ctrl-C、GUIのTORQUE OFF / E-STOPで全OFF。制御切断・100ms指令途絶、
  ホストからTeensyへの50ms通信途絶も従来どおり全OFF。
- 再開には全OFF後の再初期化・故障解消と、制御プログラムの再起動・明示的な再ONが必要。

ダンピングは速度に対する抵抗で、静止姿勢を保持するものではない。
故障した軸自身の保護停止は維持され、全12軸にダンピングを保証するものではない。
状態パケットのbit 7が `STATE_FAULT_DAMPING`、指令の軸flags bit 2が
`COMMAND_FAULT_DAMPING`。パケット長は変更していない。Web APIの `/health` と状態に
`faultDamping` / `safetyState=FAULT DAMPING` を表示する。


### Telemetryの画面操縦桿

Telemetry上部の「操縦桿」でタッチ／マウス対応の操縦画面を開けます。
「起動」から開始した歩行プログラムに接続します。画面を開くだけでは起動・トルクONしません。
画面上のLBは押すたびにON/OFFするフリップフロップです。左は前後・左右、右は旋回。
指を離すとスティックは中央に戻ります。速度上限は初期20%、LB OFF時に変更できます。
STARTはダンピング、A/B/X/Y/RBは立つ／しゃがむ／伏せる／自動屈伸／歩行復帰。
停止・姿勢変更後はLBを入れ直します。終了はプログラム停止とトルクOFFです。

ブラウザの入力は単一のWebSocketが所有し、20Hzで送信します。
画面を閉じる・フォーカスを失う・非表示・切断時にはゼロに戻し、通信が300ms途絶した場合は
サーバーと歩行プロセスの双方で無効化します。再接続でLBは自動復帰しません。
実機F710のLBは従来どおり押している間だけ有効です。画面操縦中はF710の速度入力を抑止し、
画面を閉じた後はF710のLBを一度離してから操作してください。


## Kp comparison policies (2026-11-04)

The program launcher has six comparison choices, Kp 140/120/100/80/60/40,
all with Kd 1.5. They are completed seed42 policies with 500 additional
updates from the same original deployed walk/stop model. The original policy
remains a separate choice.

In the browser, open **Pochiを起動する**, select a **歩行ポリシー**, then
press **起動**. Stop the current program before selecting another policy.
The existing keyboard, gamepad and browser joystick controls remain available.
Changing the dropdown only edits the next command; it does not start motion.

CLI examples from `/home/continue/Pochi`:

```sh
./pochi_hardware/run_kp_comparison.sh --list
./pochi_hardware/run_kp_comparison.sh 80 --check-only
# Requires connected motors/IMU, the normal preflight, and --yes for motion:
./pochi_hardware/run_kp_comparison.sh 80 --mode standup-walk --yes --joystick-speed-limit 0.9
```

The wrapper validates model hashes, the canonical observation/action contract,
reference posture and paired gains. Model/gain/guard overrides, including
abbreviated options, are refused. Existing 16 Nm estimated-PD and 6 rad/s target
guards, fault damping and emergency stop stay in the underlying runner.
Logs are separated by Kp under `logs/kp_comparison_20261104/` with the normal
metadata sidecars. These are simulation candidates; physical walking has not
been validated by this deployment.
