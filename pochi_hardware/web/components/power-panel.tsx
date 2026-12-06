"use client";
import { Button } from '@/components/ui/button';

export type PowerParam = { index: number; name: string; value: number | null; rawHex: string; ageMs: number | null };
export type PowerFrame = { type: number; name: string; canId: number; dataHex: string; ageMs: number | null; count: number };
export type PowerState = {
  connected: boolean; nodeId: number; canStarted: boolean; canHealthy: boolean; version: string | null;
  batteryVoltageV: number | null; motorVoltageV: number | null; totalCurrentA: number | null;
  temperatureC: number | null; branchCurrentA: Record<string, number | null>;
  faultBits: number; faults: string[]; outputs: Record<string, boolean>;
  params: PowerParam[]; frames: PowerFrame[];
};
export type BusState = {
  name: string; healthy: boolean; started: boolean; busOff: boolean; errorPassive: boolean;
  warning: boolean; tec: number; rec: number; lastError: string; recoveries: number; rxLost: number;
};
export type LinkStats = {
  stateHz: number; rttMs: number; receivedPackets: number; droppedPackets: number;
  invalidPackets: number; lastError: string; lateCycles?: number; maxLateMs?: number;
  realtime?: boolean; stmSequence?: number | null; stmRejectedCommands?: number | null;
  stmTransportErrors?: number | null; stmLoopMaxUs?: number | null;
};

const text = (value: number | null | undefined, digits: number, unit: string) =>
  value === null || value === undefined || !Number.isFinite(value) ? '—' : `${value.toFixed(digits)} ${unit}`;
const hex = (value: string) => value.toUpperCase().replace(/(..)(?=.)/g, '$1 ');
const BUS_ROLE: Record<string, string> = {
  can1: 'モーター ID 0-2, 6-8', can2: 'モーター ID 3-5, 9-11', can3: '電源ボード',
};

export function PowerPanel({ power, buses, stats, firmwareAllowsTorque, onClose }: {
  power: PowerState | null; buses: BusState[]; stats: LinkStats;
  firmwareAllowsTorque: boolean | undefined; onClose: () => void;
}) {
  const outputs = Object.entries(power?.outputs ?? {});
  const branches = Object.entries(power?.branchCurrentA ?? {});
  return <section className="calibration-panel power-panel" aria-label="電源とバス">
    <div className="calibration-heading">
      <div><span className="eyebrow">POWER BOARD / CAN / SPI</span><h2>電源とバスの状態</h2></div>
      <Button variant="outline" onClick={onClose}>閉じる</Button>
    </div>
    <p>読み取り専用です。電源ボードの出力を切り替える操作はここからは送りません。下の表は電源ボードから届いたCANフレームをそのまま表示しています。</p>

    <div className="calibration-status">
      <strong className={power?.connected ? 'power-ok' : 'power-bad'}>
        {power?.connected ? `電源ボード接続中 · ${power.version ?? 'バージョン未取得'}` : '電源ボードから応答なし'}</strong>
      {power && power.faults.length > 0
        ? <span className="control-error">異常: {power.faults.join(' / ')}</span>
        : <span>異常ビットなし</span>}
      {firmwareAllowsTorque === false && <span className="control-error">このSTMファームはトルクを出せない設定です (MAIN1_ALLOW_MIT=OFF)</span>}
    </div>

    <div className="power-tiles">
      <div><span>バッテリー電圧</span><strong>{text(power?.batteryVoltageV, 2, 'V')}</strong></div>
      <div><span>モーター母線電圧</span><strong>{text(power?.motorVoltageV, 2, 'V')}</strong></div>
      <div><span>合計電流</span><strong>{text(power?.totalCurrentA, 2, 'A')}</strong></div>
      <div><span>基板温度</span><strong>{text(power?.temperatureC, 1, '°C')}</strong></div>
      {branches.map(([name, value]) =>
        <div key={name}><span>分岐 {name}</span><strong>{text(value, 2, 'A')}</strong></div>)}
    </div>

    <div className="power-outputs">
      {outputs.map(([name, on]) =>
        <span key={name} className={on ? 'power-chip on' : 'power-chip'}>{name} {on ? 'ON' : 'OFF'}</span>)}
    </div>

    <h3>CANバス</h3>
    <table className="power-table">
      <thead><tr><th>バス</th><th>用途</th><th>状態</th><th>TEC</th><th>REC</th><th>最後のエラー</th><th>復帰回数</th><th>受信あふれ</th></tr></thead>
      <tbody>{buses.map(bus => <tr key={bus.name}>
        <td>{bus.name.toUpperCase()}</td><td>{BUS_ROLE[bus.name] ?? ''}</td>
        <td className={bus.healthy ? 'power-ok' : 'power-bad'}>
          {!bus.started ? '未起動' : bus.busOff ? 'BUS-OFF' : bus.errorPassive ? 'エラーパッシブ' : bus.warning ? '警告' : '正常'}</td>
        <td>{bus.tec}</td><td>{bus.rec}</td><td>{bus.lastError}</td><td>{bus.recoveries}</td><td>{bus.rxLost}</td>
      </tr>)}</tbody>
    </table>

    <h3>Orin ⇔ STM (SPI)</h3>
    <div className="power-tiles">
      <div><span>状態周期</span><strong>{text(stats.stateHz, 0, 'Hz')}</strong></div>
      <div><span>指令→STM受理</span><strong>{text(stats.rttMs, 2, 'ms')}</strong></div>
      <div><span>CRC/転送エラー</span><strong>{stats.invalidPackets}</strong></div>
      <div><span>取りこぼし</span><strong>{stats.droppedPackets}</strong></div>
      <div><span>周期遅れ</span><strong>{stats.lateCycles ?? '—'} 回 / 最大 {text(stats.maxLateMs, 2, 'ms')}</strong></div>
      <div><span>STM拒否指令</span><strong>{stats.stmRejectedCommands ?? '—'}</strong></div>
      <div><span>STM通信エラー</span><strong>{stats.stmTransportErrors ?? '—'}</strong></div>
      <div><span>STMループ最大</span><strong>{text(stats.stmLoopMaxUs, 0, 'µs')}</strong></div>
      <div><span>リアルタイム優先度</span><strong>{stats.realtime ? '有効' : '無効'}</strong></div>
    </div>
    {stats.lastError && <p className="control-error">{stats.lastError}</p>}

    <h3>電源ボードの設定値</h3>
    <table className="power-table">
      <thead><tr><th>番号</th><th>名前</th><th>値</th><th>生データ</th><th>経過</th></tr></thead>
      <tbody>{(power?.params ?? []).map(param => <tr key={param.index}>
        <td>0x{param.index.toString(16).toUpperCase().padStart(4, '0')}</td><td>{param.name}</td>
        <td>{param.value === null ? '—' : Number.isInteger(param.value) ? param.value : param.value.toFixed(3)}</td>
        <td className="power-raw">{param.ageMs === null ? '—' : hex(param.rawHex)}</td>
        <td>{text(param.ageMs, 0, 'ms')}</td>
      </tr>)}</tbody>
    </table>

    <h3>受信フレーム（生データ）</h3>
    <table className="power-table">
      <thead><tr><th>種別</th><th>CAN ID</th><th>データ</th><th>経過</th><th>受信数</th></tr></thead>
      <tbody>{(power?.frames ?? []).map(frame => <tr key={frame.type}>
        <td>{frame.type.toString().padStart(2, '0')} {frame.name}</td>
        <td className="power-raw">{frame.count ? `0x${frame.canId.toString(16).toUpperCase().padStart(8, '0')}` : '—'}</td>
        <td className="power-raw">{frame.count ? hex(frame.dataHex) : '—'}</td>
        <td>{text(frame.ageMs, 0, 'ms')}</td><td>{frame.count}</td>
      </tr>)}</tbody>
    </table>
  </section>;
}
