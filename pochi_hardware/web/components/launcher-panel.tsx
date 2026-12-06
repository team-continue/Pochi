"use client";
import { Play, Save, Square } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';

export type LauncherState = {
  joystickClaimed?: boolean; joystickEnabled?: boolean;
  command: string; runningCommand: string; running: boolean; stopping: boolean;
  pid: number | null; startedAt: number | null; exitCode: number | null; output: string[];
};
export const EMPTY_LAUNCHER: LauncherState = {
  command: '', runningCommand: '', running: false, stopping: false,
  pid: null, startedAt: null, exitCode: null, output: [],
};
const POLICY_PRESETS = [
  { id: 'original', label: '元の歩行モデル（Kp 140）',
    command: './pochi_hardware/run_v19_walk_stop.sh --mode standup-walk --yes --joystick-speed-limit 0.9' },
  ...[140, 120, 100, 80, 60, 40].map(kp => ({
    id: `kp${kp}`, label: `比較モデル · Kp ${kp} / Kd 1.5`,
    command: `./pochi_hardware/run_kp_comparison.sh ${kp} --mode standup-walk --yes --joystick-speed-limit 0.9`,
  })),
];

const KEYS = [['i', '前進+'], ['k', '前進−'], ['g', 'ゆっくり歩く'], [' ', '停止'], ['d', 'ダンピング'],
              ['1', '立つ'], ['2', 'しゃがむ'], ['r', '歩行に戻る']];

export function LauncherPanel({ launcher, connected, send, onClose, controlError }: {
  launcher: LauncherState; connected: boolean; send: (message: object) => void;
  onClose: () => void; controlError: string;
}) {
  const [draft, setDraft] = useState(launcher.command);
  const [edited, setEdited] = useState(false);
  const outputRef = useRef<HTMLPreElement>(null);
  useEffect(() => { if (!edited) setDraft(launcher.command); }, [launcher.command, edited]);
  useEffect(() => {
    const el = outputRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [launcher.output]);
  const key = (value: string) => send({ type: 'launcherKey', key: value });
  const status = launcher.running
    ? launcher.stopping ? '停止中…' : `実行中 · PID ${launcher.pid}`
    : launcher.exitCode === null ? '待機中' : `終了 · code ${launcher.exitCode}`;
  return <section className="calibration-panel launcher-panel" aria-label="プログラム起動">
    <div className="calibration-heading">
      <div><span className="eyebrow">PROGRAM LAUNCHER</span><h2>Pochiを起動する</h2></div>
      <Button variant="outline" onClick={onClose}>閉じる</Button>
    </div>
    <p>リポジトリのルートで実行されます。停止は [q] を送ってスクリプト自身にトルクOFFさせ、応答がなければ SIGINT → SIGTERM → SIGKILL の順で止めます。</p>
    <div className="launcher-command">
      <label htmlFor="walking-policy">歩行ポリシー</label>
      <select id="walking-policy" className="rounded-md border bg-background p-2"
        aria-label="歩行ポリシーを選択" disabled={!connected || launcher.running}
        value={POLICY_PRESETS.find(preset => preset.command === draft)?.id ?? 'custom'}
        onChange={event => {
          const preset = POLICY_PRESETS.find(item => item.id === event.target.value);
          if (preset) { setDraft(preset.command); setEdited(true); }
        }}>
        <option value="custom" disabled>現在のカスタムコマンド</option>
        {POLICY_PRESETS.map(preset => <option key={preset.id} value={preset.id}>{preset.label}</option>)}
      </select>
      <span>モデルとKpをセットで選択。切り替えはプログラム停止後に行います。</span>
    </div>
    <div className="launcher-command">
      <input value={draft} spellCheck={false} disabled={launcher.running} aria-label="実行するコマンド"
        onChange={event => { setDraft(event.target.value); setEdited(true); }} />
      <Button variant="outline" disabled={!connected || launcher.running || !edited || !draft.trim()}
        onClick={() => { send({ type: 'launcherSetCommand', command: draft }); setEdited(false); }}><Save />保存</Button>
      {launcher.running
        ? <Button variant="destructive" disabled={!connected || launcher.stopping}
            onClick={() => send({ type: 'launcherStop' })}><Square />停止 [q]</Button>
        : <Button disabled={!connected || !draft.trim()}
            onClick={() => { send({ type: 'launcherStart', command: draft }); setEdited(false); }}><Play />起動</Button>}
    </div>
    <div className="calibration-status"><strong>{status}</strong>
      {launcher.running && <span>{launcher.runningCommand}</span>}
      {controlError && <span className="control-error">{controlError}</span>}</div>
    <div className="launcher-keys">
      {KEYS.map(([value, label]) => <Button key={value} variant="outline" size="sm"
        disabled={!connected || !launcher.running} onClick={() => key(value)}>
        {value === ' ' ? 'space' : value} · {label}</Button>)}
    </div>
    <pre ref={outputRef} className="launcher-output" tabIndex={0} title="クリックしてキー入力をプログラムへ送れます"
      onKeyDown={event => {
        if (!launcher.running || event.metaKey || event.ctrlKey || event.altKey || event.key.length !== 1) return;
        event.preventDefault();
        key(event.key);
      }}>{launcher.output.join('\n') || '（出力はまだありません）'}</pre>
  </section>;
}
